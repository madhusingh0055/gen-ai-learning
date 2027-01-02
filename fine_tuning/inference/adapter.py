"""Adapter helper for loading PEFT LoRA weights onto a base model (requires torch/peft)."""

from __future__ import annotations

from fine_tuning.hardware import detect_hardware


def can_load_peft_adapter() -> bool:
    hw = detect_hardware()
    return bool(hw.installed_packages.get("torch") and hw.installed_packages.get("peft") and hw.installed_packages.get("transformers"))
