"""Pydantic schemas for CloudDesk fine-tuning dataset, labels, configs & inference."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CategoryLiteral = Literal["billing", "refund", "account", "technical", "subscription", "general"]
PriorityLiteral = Literal["low", "medium", "high"]


class ClassificationLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: CategoryLiteral
    priority: PriorityLiteral
    requires_human: bool


class SupportExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(min_length=1)
    template_group: str = Field(min_length=1)
    text: str = Field(min_length=1)
    category: CategoryLiteral
    priority: PriorityLiteral
    requires_human: bool
    style: str = "clear"


class LoraTrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    r: int = Field(default=8, ge=1, le=128)
    lora_alpha: int = Field(default=16, ge=1, le=256)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(default_factory=list)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1e-2)
    num_train_epochs: int = Field(default=3, ge=1, le=20)
    per_device_train_batch_size: int = Field(default=2, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=64)
    trust_remote_code: bool = False


class InferenceResponse(BaseModel):
    prediction: ClassificationLabel | None = None
    validation_errors: list[str] = Field(default_factory=list)
    model_id: str
    method: str
    latency_ms: float
    used_fallback: bool = False
    authorization_note: str = "requires_human is routing metadata only, never business authorization."
