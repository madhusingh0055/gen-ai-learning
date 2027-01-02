"""Inference generator & strict Pydantic output parsing."""

from __future__ import annotations

import json
import time
from typing import Callable

from fine_tuning.inference.loader import get_local_baseline_model
from fine_tuning.schemas import ClassificationLabel, InferenceResponse


def parse_json_prediction(raw_text: str) -> tuple[ClassificationLabel | None, list[str]]:
    try:
        parsed = json.loads(raw_text)
        return ClassificationLabel.model_validate(parsed), []
    except Exception as exc:
        return None, [f"Invalid structured prediction: {type(exc).__name__}: {exc}"]


def classify_message_local(
    message: str,
    *,
    fallback_fn: Callable[[str], ClassificationLabel] | None = None,
) -> InferenceResponse:
    t0 = time.perf_counter()
    clean = (message or "").strip()
    if not clean:
        return InferenceResponse(
            prediction=None,
            validation_errors=["message cannot be empty."],
            model_id="local-tfidf-linear-baseline",
            method="validation_error",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    try:
        mdl = get_local_baseline_model()
        pred = mdl.predict(clean)
        return InferenceResponse(
            prediction=pred,
            model_id="local-tfidf-linear-baseline",
            method="local_centroid_baseline",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    except Exception as exc:
        if fallback_fn is not None:
            pred = fallback_fn(clean)
            return InferenceResponse(
                prediction=pred,
                validation_errors=[f"Local model error; used fallback: {type(exc).__name__}"],
                model_id="fallback",
                method="fallback",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                used_fallback=True,
            )
        return InferenceResponse(
            prediction=None,
            validation_errors=[f"Local inference failed: {type(exc).__name__}: {exc}"],
            model_id="local-tfidf-linear-baseline",
            method="error",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
