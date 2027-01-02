"""Pydantic schemas for CloudDesk Multimodal AI, evidence normalization, invoices & statements."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["text", "image", "pdf", "audio"]
DocCategory = Literal["invoice", "payment_statement", "refund_confirmation", "support_screenshot", "general_document", "unknown"]


class StoredFileMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_id: str
    customer_id: str
    modality: Modality
    extension: str
    mime_type: str
    size_bytes: int
    sha256: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    expires_at: float
    malware_scan_status: str = "not_configured_local_dev"


class NormalizedEvidence(BaseModel):
    """Common evidence schema integrating multimodal outputs with RAG and LangGraph."""

    evidence_id: str
    source_file: str
    modality: Modality
    extracted_content: str
    page_number: int | None = None
    timestamp_seconds: float | None = None
    confidence: float | None = None  # None when provider/fallback supplies no real confidence
    extraction_method: str
    customer_id: str
    trust_level: Literal["untrusted_data"] = "untrusted_data"
    injection_warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class InvoiceLineItem(BaseModel):
    description: str
    quantity: float = 1.0
    unit_price: float = 0.0
    line_total: float = 0.0


class InvoiceExtraction(BaseModel):
    invoice_number: str | None = None
    invoice_date: str | None = None
    customer_id: str | None = None
    merchant: str | None = None
    currency: str | None = None
    line_items: list[InvoiceLineItem] = Field(default_factory=list)
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    arithmetic_valid: bool | None = None
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    extraction_method: str = "deterministic_regex"


class StatementTransaction(BaseModel):
    date: str
    description: str
    amount: float
    currency: str = "USD"
    reference: str | None = None


class PotentialDuplicateGroup(BaseModel):
    date: str
    amount: float
    count: int
    descriptions: list[str]
    reason: str
    confidence_note: str = "Matching date/amount is a potential duplicate signal, NOT a confirmed double charge without bank/backend verification."


class StatementAnalysis(BaseModel):
    transaction_count: int
    transactions: list[StatementTransaction] = Field(default_factory=list)
    potential_duplicates: list[PotentialDuplicateGroup] = Field(default_factory=list)
    backend_matches: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TranscriptionResult(BaseModel):
    transcript: str
    language: str | None = None
    timestamps: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float | None = None  # Never fabricated!
    duration_seconds: float | None = None
    method: str
    warnings: list[str] = Field(default_factory=list)
    untrusted_data: bool = True


class SpeechSynthesisResult(BaseModel):
    file_id: str
    format: str
    duration_seconds: float
    language: str
    voice: str
    method: str
    note: str = ""
