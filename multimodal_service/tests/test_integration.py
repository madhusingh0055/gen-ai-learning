"""Integration tests for FastAPI /multimodal/* endpoints, auth & mixed workflow."""

from __future__ import annotations

import fitz
from fastapi.testclient import TestClient

from mcp_service.security.token_validation import make_dev_token
from multimodal_service.router import create_multimodal_app
from multimodal_service.storage import PrivateFileStore


def _invoice_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Invoice Number: INV-777\nInvoice Date: 2026-12-05\nCustomer ID: cust_001\nMerchant: CloudDesk\nSubtotal: USD 49.00\nTax: USD 5.00\nTotal: USD 54.00\n",
    )
    raw = doc.tobytes()
    doc.close()
    return raw


def test_multimodal_fastapi_upload_extract_search_and_isolation(tmp_path) -> None:
    store = PrivateFileStore(base_dir=tmp_path)
    client = TestClient(create_multimodal_app(store=store))

    # Auth required
    assert client.post("/multimodal/upload", files={"file": ("inv.pdf", _invoice_pdf(), "application/pdf")}).status_code == 401

    tok_a = make_dev_token(customer_id="cust_001", scopes=["customer:read"])
    tok_b = make_dev_token(customer_id="cust_002", scopes=["customer:read"])
    h_a = {"Authorization": f"Bearer {tok_a}"}
    h_b = {"Authorization": f"Bearer {tok_b}"}

    up = client.post("/multimodal/upload", headers=h_a, files={"file": ("inv.pdf", _invoice_pdf(), "application/pdf")})
    assert up.status_code == 200
    fid = up.json()["file_id"]

    # Cross-customer file access denied with 403
    assert client.get(f"/multimodal/files/{fid}", headers=h_b).status_code == 403
    assert client.post("/multimodal/extract-invoice", headers=h_b, json={"file_id": fid}).status_code == 403

    # Authorized extraction, search, speech synthesis & mixed chat
    inv = client.post("/multimodal/extract-invoice", headers=h_a, json={"file_id": fid})
    assert inv.status_code == 200
    assert inv.json()["invoice_number"] == "INV-777"
    assert inv.json()["arithmetic_valid"] is True

    srch = client.post("/multimodal/search-document", headers=h_a, json={"file_id": fid, "query": "INV-777"})
    assert srch.status_code == 200
    assert srch.json()["count"] == 1

    chat = client.post("/multimodal/chat", headers=h_a, json={"message": "Check this invoice", "file_ids": [fid]})
    assert chat.status_code == 200
    assert "pdf" in chat.json()["modalities_detected"]

    tts = client.post("/multimodal/synthesize-speech", headers=h_a, json={"text": "Your invoice was checked."})
    assert tts.status_code == 200
    assert tts.json()["method"] == "local_placeholder_wav"
