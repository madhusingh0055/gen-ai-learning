"""Configuration, labeling policy, and explicit model metadata for fine-tuning."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

ALLOWED_CATEGORIES: tuple[str, ...] = ("billing", "refund", "account", "technical", "subscription", "general")
ALLOWED_PRIORITIES: tuple[str, ...] = ("low", "medium", "high")

# Explicit labeling policy for ambiguous multi-intent requests:
LABELING_POLICY = {
    "billing_vs_refund": (
        "Duplicate charges, failed charges, or invoice discrepancies are labeled 'billing' "
        "even when a refund is also requested; explicit refund-status/money-back requests without "
        "a billing error are labeled 'refund'."
    ),
    "priority_rules": {
        "high": "Duplicate charge, unauthorized access, account lockout, production crash, or urgent wording.",
        "medium": "Active billing/refund/subscription request or non-critical bug affecting workflow.",
        "low": "General question, feature inquiry, gratitude, or unsupported off-topic question.",
    },
    "requires_human_note": (
        "Model prediction is routing metadata ONLY — never authorization for sensitive business actions."
    ),
}


class ModelCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    license: str
    parameter_count: str
    approx_fp16_gb: float
    approx_4bit_gb: float
    recommended_backend: Literal["cpu_tiny", "cuda_gpu", "mps"]
    trust_remote_code: bool = False  # Safe default: never execute arbitrary remote code!
    notes: str = ""


MODEL_CATALOG: dict[str, ModelCandidate] = {
    "cpu_tiny_baseline": ModelCandidate(
        model_id="local-tfidf-linear-baseline",
        license="MIT (local synthetic code)",
        parameter_count="<1M sparse features",
        approx_fp16_gb=0.01,
        approx_4bit_gb=0.01,
        recommended_backend="cpu_tiny",
        notes="CPU-compatible educational baseline requiring zero multi-GB checkpoint download.",
    ),
    "smollm2_360m_instruct": ModelCandidate(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        license="Apache-2.0",
        parameter_count="360M",
        approx_fp16_gb=0.72,
        approx_4bit_gb=0.25,
        recommended_backend="cpu_tiny",
        notes="Small instruction model for CPU/laptop SFT & LoRA learning (verify tokenizer/chat template on download).",
    ),
    "qwen2_5_1_5b_instruct": ModelCandidate(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        license="Apache-2.0",
        parameter_count="1.5B",
        approx_fp16_gb=3.0,
        approx_4bit_gb=1.1,
        recommended_backend="cuda_gpu",
        notes="Recommended GPU path for LoRA/QLoRA (requires CUDA + >=6 GB VRAM for comfortable training).",
    ),
}

SYSTEM_CLASSIFIER_PROMPT = (
    "You are a CloudDesk customer support classifier. "
    "Return ONLY valid JSON with keys: category (billing|refund|account|technical|subscription|general), "
    "priority (low|medium|high), requires_human (boolean). Do not invent customer details."
)
