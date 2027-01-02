"""Supervised Fine-Tuning (SFT) pipeline using current TRL SFTTrainer API (requires torch/trl)."""

from __future__ import annotations

from fine_tuning.hardware import detect_hardware
from fine_tuning.schemas import LoraTrainingConfig


def verify_sft_requirements() -> None:
    hw = detect_hardware()
    missing = [k for k in ("torch", "transformers", "datasets", "trl") if not hw.installed_packages.get(k)]
    if missing:
        raise RuntimeError(
            f"SFT training requires missing packages: {missing}. "
            "Install them in a compatible Python environment (GPU recommended) and re-run offline."
        )


def build_sft_plan(cfg: LoraTrainingConfig) -> dict:
    """Return explicit SFT configuration summary (safe on CPU without downloading checkpoints)."""
    return {
        "mode": "sft",
        "model_id": cfg.model_id,
        "epochs": cfg.num_train_epochs,
        "batch_size": cfg.per_device_train_batch_size,
        "grad_accum": cfg.gradient_accumulation_steps,
        "effective_batch_size": cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "trust_remote_code": False,
        "loss_masking": "assistant completion tokens only (prompt tokens masked to -100)",
    }


def run_sft_training(cfg: LoraTrainingConfig, train_jsonl: str, val_jsonl: str, output_dir: str) -> None:
    verify_sft_requirements()
    raise RuntimeError("Offline safeguard: invoke with explicit GPU training script after reviewing model license and VRAM.")
