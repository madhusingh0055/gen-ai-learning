"""Hardware detection, LoRA target module discovery, QLoRA guard & loss tracker tests."""

from __future__ import annotations

import pytest

from fine_tuning.hardware import detect_hardware
from fine_tuning.optimization.distillation import validate_teacher_label
from fine_tuning.schemas import LoraTrainingConfig
from fine_tuning.training.callbacks import LocalTrainingTracker, check_finite_loss
from fine_tuning.training.lora import build_lora_config, discover_target_modules
from fine_tuning.training.qlora import get_qlora_bnb_config


def test_hardware_detection_and_qlora_refuses_silently_falling_back() -> None:
    hw = detect_hardware()
    assert hw.cpu_count >= 1
    assert "torch" in hw.installed_packages
    if not hw.qlora_supported:
        with pytest.raises(RuntimeError, match="QLoRA is NOT supported"):
            get_qlora_bnb_config()


def test_lora_discovers_target_modules_from_actual_architecture() -> None:
    layers = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.v_proj", "model.norm"]
    found = discover_target_modules(layers)
    assert found == ["q_proj", "v_proj"]

    cfg = LoraTrainingConfig(model_id="HuggingFaceTB/SmolLM2-360M-Instruct")
    built = build_lora_config(cfg, model_module_names=layers)
    assert built["target_modules"] == ["q_proj", "v_proj"]
    assert built["save_adapter_separately"] is True

    with pytest.raises(ValueError):
        build_lora_config(cfg, model_module_names=["unrelated.layer"])


def test_non_finite_loss_and_early_stopping_and_distillation_validation() -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        check_finite_loss(float("nan"))

    tr = LocalTrainingTracker()
    tr.log_step(1, train_loss=1.2, val_loss=1.0)
    tr.log_step(2, train_loss=0.9, val_loss=1.1)
    tr.log_step(3, train_loss=0.8, val_loss=1.2)
    assert tr.should_early_stop(patience=2) is True

    ok = validate_teacher_label('{"category":"billing","priority":"high","requires_human":false}')
    assert ok["valid"] is True
    bad = validate_teacher_label('{"category":"invalid_cat"}')
    assert bad["valid"] is False
