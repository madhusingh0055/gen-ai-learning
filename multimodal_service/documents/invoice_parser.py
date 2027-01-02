"""Invoice extraction pipeline with arithmetic validation and zero fabricated fields."""

from __future__ import annotations

import re

from multimodal_service.schemas import InvoiceExtraction, InvoiceLineItem

_INV_NUM = re.compile(r"Invoice\s*(?:No|Number|#)?[:\s]+([A-Za-z0-9_-]+)", re.IGNORECASE)
_INV_DATE = re.compile(r"(?:Invoice\s*)?Date[:\s]+(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})", re.IGNORECASE)
_CUST_ID = re.compile(r"Customer\s*(?:ID)?[:\s]+(cust_[A-Za-z0-9_-]+|C\d{3,})", re.IGNORECASE)
_MERCHANT = re.compile(r"(?:Merchant|Issuer|From)[:\s]+(.+)", re.IGNORECASE)
_SUBTOTAL = re.compile(r"Subtotal[:\s]+(?:([A-Z]{3}|\$|€|₹)\s*)?(\d+(?:\.\d{1,2})?)", re.IGNORECASE)
_TAX = re.compile(r"Tax(?:es)?[:\s]+(?:([A-Z]{3}|\$|€|₹)\s*)?(\d+(?:\.\d{1,2})?)", re.IGNORECASE)
_TOTAL = re.compile(r"(?im)^\s*(?:Grand\s*)?Total[:\s]+(?:([A-Z]{3}|\$|€|₹)\s*)?(\d+(?:\.\d{1,2})?)")
_LINE_ITEM = re.compile(r"^[-*]?\s*([A-Za-z0-9 ,._-]+?)\s+(\d+)\s*x\s*(\d+(?:\.\d{1,2})?)\s*=\s*(\d+(?:\.\d{1,2})?)\s*$", re.MULTILINE)


def _norm_currency(sym: str | None) -> str | None:
    if not sym:
        return None
    return {"$": "USD", "€": "EUR", "₹": "INR"}.get(sym.strip(), sym.strip().upper())


def extract_invoice_from_text(text: str) -> InvoiceExtraction:
    raw = str(text or "")
    m_num = _INV_NUM.search(raw)
    m_date = _INV_DATE.search(raw)
    m_cust = _CUST_ID.search(raw)
    m_merch = _MERCHANT.search(raw)
    m_sub = _SUBTOTAL.search(raw)
    m_tax = _TAX.search(raw)
    m_tot = _TOTAL.search(raw)

    currency = _norm_currency(
        (m_tot.group(1) if m_tot else None)
        or (m_sub.group(1) if m_sub else None)
        or (m_tax.group(1) if m_tax else None)
    )
    subtotal = float(m_sub.group(2)) if m_sub else None
    tax = float(m_tax.group(2)) if m_tax else None
    total = float(m_tot.group(2)) if m_tot else None

    items = [
        InvoiceLineItem(
            description=m.group(1).strip(),
            quantity=float(m.group(2)),
            unit_price=float(m.group(3)),
            line_total=float(m.group(4)),
        )
        for m in _LINE_ITEM.finditer(raw)
    ]

    missing: list[str] = []
    for label, val in (
        ("invoice_number", m_num),
        ("invoice_date", m_date),
        ("customer_id", m_cust),
        ("merchant", m_merch),
        ("subtotal", m_sub),
        ("tax", m_tax),
        ("total", m_tot),
    ):
        if val is None:
            missing.append(label)

    warnings: list[str] = []
    arithmetic_valid: bool | None = None
    if subtotal is not None and tax is not None and total is not None:
        expected = round(subtotal + tax, 2)
        arithmetic_valid = abs(expected - round(total, 2)) <= 0.02
        if not arithmetic_valid:
            warnings.append(f"Arithmetic mismatch: subtotal ({subtotal}) + tax ({tax}) = {expected} != total ({total}).")
    if missing:
        warnings.append(f"Missing invoice fields (not invented): {missing}")

    return InvoiceExtraction(
        invoice_number=m_num.group(1).strip() if m_num else None,
        invoice_date=m_date.group(1).strip() if m_date else None,
        customer_id=m_cust.group(1).strip() if m_cust else None,
        merchant=m_merch.group(1).strip() if m_merch else None,
        currency=currency,
        line_items=items,
        subtotal=subtotal,
        tax=tax,
        total=total,
        arithmetic_valid=arithmetic_valid,
        missing_fields=missing,
        warnings=warnings,
    )
