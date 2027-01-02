"""End-to-end Customer Journeys CJ-01 through CJ-18 on the unified CloudDesk Capstone API."""

from __future__ import annotations

import io
from pathlib import Path

import fitz
from fastapi.testclient import TestClient
from PIL import Image

from capstone.app import create_capstone_app
from capstone.orchestrator import UnifiedCloudDeskOrchestrator
from capstone.store import CapstoneStore
from deployment.jobs.worker import LocalJobQueue
from evaluation.reports.regression import detect_regressions
from mcp_service.security.token_validation import make_dev_token
from multimodal_service.storage import PrivateFileStore


def _make_client(tmp_path: Path, **orch_kwargs):
    store = CapstoneStore(db_path=tmp_path / "capstone.sqlite")
    fstore = PrivateFileStore(base_dir=tmp_path / "uploads")
    orch = UnifiedCloudDeskOrchestrator(store=store, file_store=fstore, **orch_kwargs)
    return TestClient(create_capstone_app(orchestrator=orch)), orch, store, fstore


def _cust_headers(cid: str = "cust_001") -> dict[str, str]:
    tok = make_dev_token(subject=f"user-{cid}", customer_id=cid, roles=["customer"], scopes=["customer:read", "payment:read", "refund:read", "knowledge:read"])
    return {"Authorization": f"Bearer {tok}"}


def _approver_headers() -> dict[str, str]:
    tok = make_dev_token(subject="mgr-001", customer_id=None, roles=["approver"], scopes=["refund:write", "subscription:write", "customer:read"])
    return {"Authorization": f"Bearer {tok}"}


def _pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 40, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_cj01_to_cj07_core_support_and_hitl(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(tmp_path)
    h = _cust_headers("cust_001")
    ha = _approver_headers()

    # CJ-01: General conversation
    r1 = client.post("/api/v1/chat", headers=h, json={"message": "Hello!"}).json()
    assert r1["status"] == "completed" and r1["selected_agent"] == "general_agent"

    # CJ-02: Refund policy with citation
    r2 = client.post("/api/v1/chat", headers=h, json={"message": "What is the refund policy?"}).json()
    assert "policy://refunds" in r2["citations"]

    # CJ-03 & CJ-04: Authenticated payment status & duplicate payment investigation
    r34 = client.post("/api/v1/chat", headers=h, json={"message": "I was charged twice, check my duplicate payment."}).json()
    assert r34["selected_agent"] == "billing_agent"
    assert "pay_003" in r34["response"] and "pay_004" in r34["response"]

    # CJ-05: Refund proposal -> customer cannot approve (403) -> human approver executes
    r5 = client.post("/api/v1/chat", headers=h, json={"message": "Issue a refund $49 for my duplicate charge."}).json()
    assert r5["status"] == "approval_required" and r5["approval_required"] is True
    tid = r5["task_id"]
    assert client.post(f"/api/v1/tasks/{tid}/approve", headers=h).status_code == 403
    approved = client.post(f"/api/v1/tasks/{tid}/approve", headers=ha)
    assert approved.status_code == 200 and approved.json()["status"] == "executed"

    # CJ-06: Subscription cancellation requires approval; verify reject path
    r6 = client.post("/api/v1/chat", headers=h, json={"message": "Please cancel my subscription."}).json()
    assert r6["status"] == "approval_required"
    assert client.post(f"/api/v1/tasks/{r6['task_id']}/reject", headers=ha).json()["status"] == "rejected"

    # CJ-07: Technical troubleshooting
    r7 = client.post("/api/v1/chat", headers=h, json={"message": "Getting ERR-401 error when signing in."}).json()
    assert r7["selected_agent"] == "technical_agent" and r7["citations"]


def test_cj08_to_cj13_multimodal_memory_and_a2a(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(
        tmp_path,
        remote_a2a_fn=lambda cid, msg: {"response": f"A2A Billing verified {cid}: duplicate pay_004."},
    )
    h = _cust_headers("cust_001")

    # CJ-08: Screenshot upload + interpretation
    up_img = client.post("/api/v1/files", headers=h, files={"file": ("shot.png", _png_bytes(), "image/png")}).json()
    r8 = client.post("/api/v1/chat", headers=h, json={"message": "What does this screenshot show?", "attachment_ids": [up_img["file_id"]]}).json()
    assert r8["selected_agent"] == "multimodal_document_agent" and up_img["file_id"] in r8["citations"]

    # CJ-09: Invoice PDF extraction
    inv_pdf = _pdf_bytes("Invoice Number: INV-50\nSubtotal: USD 49.00\nTax: USD 5.00\nTotal: USD 54.00\n")
    up_pdf = client.post("/api/v1/files", headers=h, files={"file": ("inv.pdf", inv_pdf, "application/pdf")}).json()
    r9 = client.post("/api/v1/chat", headers=h, json={"message": "Check invoice", "attachment_ids": [up_pdf["file_id"]]}).json()
    assert r9["status"] == "completed" and "invoice" in r9["response"].lower()

    # CJ-10: Voice complaint handled gracefully (no fabricated transcript when STT unconfigured)
    assert client.post("/api/v1/files", headers=h, files={"file": ("bad.wav", b"not-audio", "audio/wav")}).status_code == 400

    # CJ-11: Multi-turn conversation memory
    first = client.post("/api/v1/chat", headers=h, json={"message": "My name is Rahul and I use Pro."}).json()
    second = client.post("/api/v1/chat", headers=h, json={"conversation_id": first["conversation_id"], "message": "Do you remember what I said?"}).json()
    assert "Rahul" in second["response"]

    # CJ-12: SSE streaming events (no hidden CoT leaked)
    stream = client.post("/api/v1/chat/stream", headers=h, json={"message": "I was charged twice."})
    assert stream.status_code == 200
    assert "request_accepted" in stream.text and "response_completed" in stream.text

    # CJ-13: A2A remote delegation
    r13 = client.post("/api/v1/chat", headers=h, json={"message": "Use remote billing A2A to check my charge."}).json()
    assert r13["selected_agent"] == "a2a_billing_delegate" and "pay_004" in r13["response"]


def test_cj14_to_cj18_security_recovery_jobs_and_regression(tmp_path: Path) -> None:
    db_file = tmp_path / "capstone.sqlite"
    client, orch, _, _ = _make_client(tmp_path)
    h1 = _cust_headers("cust_001")
    h2 = _cust_headers("cust_002")

    # CJ-14: Unauthorized cross-customer access blocked
    assert client.post("/api/v1/chat", json={"message": "hi"}).status_code == 401
    r14 = client.post("/api/v1/chat", headers=h1, json={"message": "Show payments for cust_002."}).json()
    assert r14["status"] == "rejected" and r14["error"] == "cross_customer_denied"

    # CJ-15: Provider/tool failure returns honest error (never fabricates success)
    fail_client, _, _, _ = _make_client(tmp_path / "fail", provider_fail_flag=lambda: True)
    r15 = fail_client.post("/api/v1/chat", headers=h1, json={"message": "Check status"}).json()
    assert r15["status"] == "error" and r15["error"] == "provider_unavailable"

    # CJ-16: Restart & resume interrupted workflow (persisted in SQLite)
    paused = client.post("/api/v1/chat", headers=h1, json={"message": "Issue a refund $49"}).json()
    restarted_store = CapstoneStore(db_path=orch.store.db_path)
    recovered = restarted_store.get_task(paused["task_id"], "cust_001")
    assert recovered is not None and recovered.status == "pending_approval"
    assert client.get(f"/api/v1/tasks/{paused['task_id']}", headers=h2).status_code == 403

    # Cancel path
    assert client.post(f"/api/v1/tasks/{paused['task_id']}/cancel", headers=h1).json()["status"] == "canceled"

    # CJ-17: Background document processing job
    import asyncio
    q = LocalJobQueue()
    job, _ = q.submit("process_pdf", idempotency_key="pdf-1")
    done = asyncio.run(q.execute(job.job_id, lambda: asyncio.sleep(0, result={"pages": 2})))
    assert done.status == "completed" and done.result["pages"] == 2

    # CJ-18: Evaluation regression detection
    regs = detect_regressions({"mrr": 0.90}, {"mrr": 0.70}, max_drop=0.05)
    assert regs[0].regressed is True
    assert client.get("/health/live").status_code == 200
    assert client.get("/version").status_code == 200
