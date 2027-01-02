"""Model context profiles (never fabricate unknown model context limits)."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "context_engineering" / "data"
OFFLOAD_DB_PATH = Path(os.getenv("CONTEXT_OFFLOAD_DB_PATH", str(DATA_DIR / "context_store.sqlite")))


class ModelContextProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = "nvidia_nim"
    model_id: str = Field(min_length=1)
    max_context_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    token_counting_strategy: str = "conservative_estimate"  # provider | tokenizer | conservative_estimate
    supports_tool_calling: bool = True
    supports_prompt_caching: bool = False  # Never claim caching unless explicitly documented/verified
    safety_margin_tokens: int = Field(default=512, ge=0)


# Explicitly configured local defaults (override via env for your exact NVIDIA NIM model).
DEFAULT_CONTEXT_BUDGET: dict[str, int] = {
    "system": 1500,
    "conversation": 3000,
    "retrieval": 5000,
    "tools": 2000,
    "memory": 1500,
    "output_reserve": 2000,
    "safety_margin": 1000,
}

# Only list profiles whose limits are explicitly configured — unknown models raise ValueError!
CONFIGURED_PROFILES: dict[str, ModelContextProfile] = {
    "explicit-16k-dev": ModelContextProfile(
        provider="nvidia_nim",
        model_id="explicit-16k-dev",
        max_context_tokens=16384,
        max_output_tokens=2048,
        token_counting_strategy="conservative_estimate",
        supports_tool_calling=True,
        supports_prompt_caching=False,
        safety_margin_tokens=1000,
    ),
}


def load_model_profile(
    model_id: str | None = None,
    *,
    max_context_tokens: int | None = None,
    max_output_tokens: int | None = None,
) -> ModelContextProfile:
    """Return an explicitly configured ModelContextProfile.

    Never fabricates context limits for unknown NVIDIA NIM models: callers must
    pass explicit limits or configure CONTEXT_MAX_TOKENS/CONTEXT_MAX_OUTPUT_TOKENS.
    """
    active_model = model_id or os.getenv("NVIDIA_MODEL") or ""
    if active_model in CONFIGURED_PROFILES and max_context_tokens is None:
        return CONFIGURED_PROFILES[active_model]

    env_ctx = os.getenv("CONTEXT_MAX_TOKENS")
    env_out = os.getenv("CONTEXT_MAX_OUTPUT_TOKENS")
    ctx_limit = max_context_tokens if max_context_tokens is not None else (int(env_ctx) if env_ctx else None)
    out_limit = max_output_tokens if max_output_tokens is not None else (int(env_out) if env_out else None)

    if not active_model:
        raise ValueError("Model identifier is required (set NVIDIA_MODEL or pass model_id).")
    if ctx_limit is None or out_limit is None:
        raise ValueError(
            f"Context window limits for model '{active_model}' are unknown. "
            "Provide explicit max_context_tokens and max_output_tokens (or set CONTEXT_MAX_TOKENS / CONTEXT_MAX_OUTPUT_TOKENS)."
        )
    return ModelContextProfile(
        provider="nvidia_nim",
        model_id=active_model,
        max_context_tokens=ctx_limit,
        max_output_tokens=out_limit,
        token_counting_strategy="conservative_estimate",
        supports_prompt_caching=False,
    )
