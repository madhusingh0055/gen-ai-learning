"""QLoRA 4-bit NF4 guard — REFUSES silently falling back on unsupported hardware."""

from __future__ import annotations

from fine_tuning.hardware import detect_hardware
from fine_tuning.schemas import LoraTrainingConfig


def get_qlora_bnb_config() -> dict:
    hw = detect_hardware()
    if not hw.qlora_supported:
        raise RuntimeError(
            f"QLoRA is NOT supported on this machine: {hw.qlora_reason} "
            "Refusing to silently substitute a different algorithm and label it QLoRA."
        )
    return {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "bfloat16",
    }


def run_qlora_training(cfg: LoraTrainingConfig, output_dir: str) -> None:
    _ = get_qlora_bnb_config()
    raise RuntimeError("QLoRA execution is strictly an offline GPU CLI workflow.")
