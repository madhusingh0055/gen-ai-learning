"""Post-training quantization metadata & honest backend check."""

from __future__ import annotations

from fine_tuning.hardware import detect_hardware


def check_quantization_support() -> dict:
    hw = detect_hardware()
    return {
        "cuda_4bit_supported": hw.qlora_supported,
        "cpu_dynamic_int8_supported": bool(hw.installed_packages.get("torch")),
        "note": "Post-training quantization reduces memory/latency of trained weights; it is NOT fine-tuning.",
    }
