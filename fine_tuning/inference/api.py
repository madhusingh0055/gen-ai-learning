"""FastAPI inference-only router (/fine-tuning/*). NO training endpoints exposed publicly."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, ConfigDict, Field

from fine_tuning.config import ARTIFACTS_DIR, MODEL_CATALOG
from fine_tuning.hardware import detect_hardware
from fine_tuning.inference.generator import classify_message_local


class ClassifyLocalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, examples=["My payment was deducted twice and I need a refund."])


def build_fine_tuning_router() -> APIRouter:
    router = APIRouter(prefix="/fine-tuning", tags=["Fine-Tuning Inference"])

    @router.post("/classify")
    def classify_endpoint(payload: ClassifyLocalRequest) -> dict[str, Any]:
        return classify_message_local(payload.message).model_dump()

    @router.get("/models")
    def models_endpoint() -> dict[str, Any]:
        return {
            "models": {k: v.model_dump() for k, v in MODEL_CATALOG.items()},
            "hardware": detect_hardware().model_dump(),
            "note": "Training is strictly an offline CLI workflow — no public training endpoints are exposed.",
        }

    @router.get("/metrics")
    def metrics_endpoint() -> dict[str, Any]:
        path = ARTIFACTS_DIR / "baseline_metrics.json"
        if not path.exists():
            return {"available": False, "note": "Run python -m fine_tuning.evaluation.evaluate_base first."}
        return {"available": True, "baseline": json.loads(path.read_text(encoding="utf-8"))}

    @router.get("/health")
    def health_endpoint() -> dict[str, Any]:
        hw = detect_hardware()
        return {
            "status": "ok",
            "recommended_path": hw.recommended_path,
            "qlora_supported": hw.qlora_supported,
        }

    return router


def create_fine_tuning_app() -> FastAPI:
    app = FastAPI(title="CloudDesk Fine-Tuning Inference API", version="1.0.0")
    app.include_router(build_fine_tuning_router())
    return app
