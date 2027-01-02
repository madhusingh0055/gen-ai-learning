"""LoRA configuration & architecture-aware target module discovery (PEFT)."""

from __future__ import annotations

from typing import Iterable

from fine_tuning.hardware import detect_hardware
from fine_tuning.schemas import LoraTrainingConfig

_KNOWN_PROJECTION_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "c_attn", "query", "value")


def discover_target_modules(module_names: Iterable[str]) -> list[str]:
    """Select LoRA target modules from ACTUAL model architecture layer names."""
    found: set[str] = set()
    for name in module_names:
        leaf = name.split(".")[-1]
        if leaf in _KNOWN_PROJECTION_NAMES:
            found.add(leaf)
    return sorted(found)


def build_lora_config(cfg: LoraTrainingConfig, model_module_names: Iterable[str] | None = None) -> dict:
    targets = list(cfg.target_modules)
    if not targets and model_module_names is not None:
        targets = discover_target_modules(model_module_names)
    if not targets:
        raise ValueError("No LoRA target modules found or specified for this model architecture.")
    return {
        "r": cfg.r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "target_modules": targets,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "save_adapter_separately": True,
    }


def run_lora_training(cfg: LoraTrainingConfig, output_dir: str) -> None:
    hw = detect_hardware()
    missing = [k for k in ("torch", "transformers", "peft", "trl") if not hw.installed_packages.get(k)]
    if missing:
        raise RuntimeError(f"LoRA training unavailable — missing packages: {missing}.")
    raise RuntimeError("Review checkpoint download size and invoke on target hardware.")
