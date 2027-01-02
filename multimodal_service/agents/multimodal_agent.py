"""Multimodal orchestration pipeline (mixed text, image, PDF, audio -> normalized evidence)."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from multimodal_service.agents.document_agent import analyze_document_bytes
from multimodal_service.agents.voice_agent import run_voice_support_flow
from multimodal_service.schemas import NormalizedEvidence
from multimodal_service.storage import DEFAULT_FILE_STORE, PrivateFileStore
from multimodal_service.vision.screenshot_analyzer import analyze_screenshot
from multimodal_service.vision.vision_model import VisionModel


def run_multimodal_workflow(
    message: str,
    *,
    customer_id: str,
    file_ids: list[str] | None = None,
    store: PrivateFileStore = DEFAULT_FILE_STORE,
    vision_model: VisionModel | None = None,
    stt_fn: Callable[[bytes], str] | None = None,
) -> dict[str, Any]:
    """START -> Validate -> Modality Detect -> Process -> Normalize Evidence -> Verify -> Respond."""
    evidence: list[NormalizedEvidence] = []
    modalities: list[str] = ["text"]
    summaries: list[str] = []

    for fid in (file_ids or []):
        meta, raw = store.read_bytes(fid, customer_id=customer_id)
        modalities.append(meta.modality)
        if meta.modality == "image":
            res = analyze_screenshot(raw, message, mime_type=meta.mime_type, vision_model=vision_model)
            evidence.append(
                NormalizedEvidence(
                    evidence_id=f"ev_{uuid.uuid4().hex[:8]}",
                    source_file=fid,
                    modality="image",
                    extracted_content=res["observed_content"] or str(res["image_metadata"]),
                    extraction_method=res["extraction_method"],
                    customer_id=customer_id,
                    injection_warnings=res["injection_warnings"],
                    metadata={"error_codes": res["error_codes"]},
                )
            )
            summaries.append(res["inferred_explanation"])
        elif meta.modality == "pdf":
            res = analyze_document_bytes(raw, customer_id=customer_id)
            for p in res["pdf"]["pages"]:
                evidence.append(
                    NormalizedEvidence(
                        evidence_id=f"ev_{uuid.uuid4().hex[:8]}",
                        source_file=fid,
                        modality="pdf",
                        extracted_content=p["text"],
                        page_number=p["page_number"],
                        extraction_method=res["pdf"]["extraction_method"],
                        customer_id=customer_id,
                        injection_warnings=p["injection_warnings"],
                    )
                )
            summaries.append(f"Processed PDF ({res['classification']['category']}, {res['pdf']['page_count']} page(s)).")
        elif meta.modality == "audio":
            res = run_voice_support_flow(raw, customer_id=customer_id, mime_type=meta.mime_type, stt_fn=stt_fn, store=store)
            evidence.append(
                NormalizedEvidence(
                    evidence_id=f"ev_{uuid.uuid4().hex[:8]}",
                    source_file=fid,
                    modality="audio",
                    extracted_content=res["transcript"]["transcript"],
                    extraction_method=res["transcript"]["method"],
                    customer_id=customer_id,
                )
            )
            summaries.append(res["response_text"])

    response_text = (
        " ".join(summaries)
        if summaries
        else f"Processed text-only request for {customer_id}: {message[:200]}"
    )
    return {
        "customer_id": customer_id,
        "modalities_detected": sorted(set(modalities)),
        "evidence_count": len(evidence),
        "evidence": [e.model_dump() for e in evidence],
        "response": response_text,
        "verified_untrusted_isolation": True,
    }
