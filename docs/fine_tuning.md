# Fine-Tuning, LoRA, QLoRA, Quantization & Distillation — CloudDesk Guide

## 1. Pretraining vs. SFT vs. Instruction Tuning
- **Pretraining:** Self-supervised next-token prediction over massive corpora.
- **SFT (Supervised Fine-Tuning):** Training on curated `(prompt, ideal_response)` pairs with prompt tokens masked (`-100`) so loss focuses on assistant completions.
- **Instruction Tuning:** SFT across diverse task instructions so the model follows structured formats and constraints.

## 2. PEFT, LoRA & QLoRA
- **PEFT:** Parameter-Efficient Fine-Tuning updates a tiny subset of parameters while keeping base weights frozen.
- **LoRA:** Injects trainable low-rank matrices (`B @ A`, rank `r`, scaling `lora_alpha / r`, dropout) into discovered attention/MLP projections (`discover_target_modules()`). Adapters save separately from the base model.
- **QLoRA:** Loads the frozen base model in **4-bit NF4** with **double quantization** and trains LoRA adapters in `bfloat16`/`float16` compute dtype. Requires CUDA + `bitsandbytes` — `fine_tuning/training/qlora.py` explicitly raises instead of silently substituting another algorithm on CPU/MPS!

## 3. Quantization vs. Fine-Tuning vs. Distillation
- **Quantization:** Compresses trained weights (e.g., FP16 → INT8/INT4) to shrink memory and lower latency; it does **not** teach new task behavior.
- **Knowledge Distillation:** Uses a stronger teacher model to label synthetic data for a smaller student. Always validate teacher JSON (`validate_teacher_label()`), respect teacher licensing, and never send real customer PII externally.

## 4. Fine-Tuning vs. RAG
| Use RAG when | Use Fine-Tuning when |
|---|---|
| Facts/policies change frequently | Output format, style, or routing behavior must be consistent |
| Citations and provenance are required | Reducing per-request prompt length / latency on narrow tasks |
| Customer-specific live records | Teaching domain conventions not reliably prompted |

## 5. Security & Governance
- Synthetic training data only (`train.jsonl`, `validation.jsonl`, `test.jsonl` grouped by `template_group` to prevent split leakage).
- `trust_remote_code=False` by default.
- Training is strictly an offline CLI workflow (no public training API).
- `requires_human` is routing metadata only — never authorization for financial or sensitive actions.

## 6. Interview Questions
1. Why mask prompt tokens during SFT loss calculation?
2. What are `r`, `lora_alpha`, and `target_modules` in LoRA?
3. Why does QLoRA use NF4 + double quantization?
4. Why can't you silently fall back to LoRA on CPU and report it as QLoRA?
5. How do you prevent train/validation/test leakage in synthetic template datasets?
6. When should you pick RAG over fine-tuning (and vice versa)?
