"""Screenshot analysis separating observed content from inferred troubleshooting."""

from __future__ import annotations

import re
from typing import Any

from context_engineering.security import detect_injection
from multimodal_service.vision.image_processor import inspect_image
from multimodal_service.vision.vision_model import VisionCapabilityError, VisionModel

_ERR_CODE_RE = re.compile(r"\b(?:ERR[-_]?\d{3,4}|HTTP\s*\d{3}|[A-Z]{2,6}-\d{3,5})\b", re.IGNORECASE)


def analyze_screenshot(
    image_bytes: bytes,
    user_question: str,
    *,
    mime_type: str = "image/png",
    vision_model: VisionModel | None = None,
    observed_text_override: str | None = None,
) -> dict[str, Any]:
    meta = inspect_image(image_bytes)
    model = vision_model or VisionModel()
    extraction_method = "vision_model"
    observed_text = ""
    warnings: list[str] = []

    if observed_text_override is not None:
        observed_text = observed_text_override
        extraction_method = "ocr_or_provided_text"
    else:
        try:
            res = model.analyze(
                image_bytes,
                (
                    "Describe strictly what is VISIBLE in this customer support screenshot: "
                    "visible error text, error codes, and UI elements. Do NOT invent hidden text. "
                    f"Customer question: {user_question}"
                ),
                mime_type=mime_type,
            )
            observed_text = str(res["output"])
        except VisionCapabilityError as exc:
            warnings.append(str(exc))
            extraction_method = "metadata_only_no_vision_model"
            observed_text = ""

    codes = sorted({m.group(0).upper() for m in _ERR_CODE_RE.finditer(observed_text)})
    injection_warnings = detect_injection(observed_text)
    if injection_warnings:
        warnings.append("Potential prompt injection detected inside screenshot text; treated strictly as untrusted data.")

    # Match local troubleshooting docs when error codes exist
    kb_matches: list[str] = []
    if any("401" in c for c in codes):
        kb_matches.append("docs/customer_support/err_401_troubleshooting.md")
    if "duplicate" in observed_text.lower() or "twice" in user_question.lower():
        kb_matches.append("docs/customer_support/duplicate_charge_guide.md")

    return {
        "image_metadata": meta,
        "extraction_method": extraction_method,
        "observed_content": observed_text,
        "error_codes": codes,
        "matched_troubleshooting_docs": kb_matches,
        "inferred_explanation": (
            f"Detected error indicator(s) {codes}. Review matched troubleshooting documentation."
            if codes
            else "No explicit error code observed; review metadata or enable a vision model / OCR."
        ),
        "safe_next_steps": [
            "Verify account/session status without sharing passwords.",
            "Collect correlation ID if the issue persists.",
        ],
        "warnings": warnings,
        "injection_warnings": injection_warnings,
        "untrusted_data": True,
    }
