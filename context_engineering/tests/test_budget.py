"""Tests for model limits, token counting, budget validation, reallocation & overflow."""

from __future__ import annotations

import pytest

from context_engineering.budget_manager import (
    ContextOverflowError,
    build_default_budget,
    enforce_priority_budget,
    reallocate_budget,
    validate_budget_against_model,
)
from context_engineering.config import ModelContextProfile, load_model_profile
from context_engineering.schemas import ContextItem
from context_engineering.tokenizer import count_tokens


def test_unknown_model_limits_require_explicit_config() -> None:
    with pytest.raises(ValueError, match="unknown"):
        load_model_profile("unknown-nvidia-model-xyz")

    prof = load_model_profile("custom-model", max_context_tokens=8192, max_output_tokens=1024)
    assert prof.max_context_tokens == 8192


def test_token_counting_modes() -> None:
    est = count_tokens("Hello PAY-102 world!")
    assert est.is_estimated is True
    assert est.method == "conservative_estimate"
    assert est.tokens > 0

    prov = count_tokens("abc def", provider_counter=lambda s: 7)
    assert prov.is_estimated is False
    assert prov.method == "provider"
    assert prov.tokens == 7


def test_budget_overflow_and_mandatory_preservation() -> None:
    small_profile = ModelContextProfile(model_id="small", max_context_tokens=100, max_output_tokens=20, safety_margin_tokens=10)
    too_big = build_default_budget()
    with pytest.raises(ValueError, match="exceeds"):
        validate_budget_against_model(too_big, small_profile)

    tiny_budget = build_default_budget(
        {"system": 50, "conversation": 10, "retrieval": 10, "tools": 0, "memory": 0, "output_reserve": 20, "safety_margin": 10}
    )
    items = [
        ContextItem(item_id="sys", source="system", content="Sec", estimated_tokens=80, priority=10, trust_level="system_trusted", mandatory=True),
    ]
    with pytest.raises(ContextOverflowError):
        enforce_priority_budget(items, tiny_budget, small_profile)

    # Reallocation shifts unused memory/tools tokens to retrieval
    base = build_default_budget()
    re = reallocate_budget(base, {"conversation": 500, "retrieval": 6500, "tools": 100, "memory": 100})
    assert re.retrieval > base.retrieval
