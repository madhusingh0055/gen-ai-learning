"""Upload validation, magic bytes, malware hook, retention & cross-customer storage tests."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest
from PIL import Image

from multimodal_service.config import MultimodalLimits
from multimodal_service.storage import PrivateFileStore, StorageAccessError
from multimodal_service.validators import UploadValidationError, validate_upload_bytes


def _png_bytes(w: int = 32, h: int = 32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (12, 80, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_valid_png_and_spoofed_extension_rejected() -> None:
    png = _png_bytes()
    res = validate_upload_bytes(png, "shot.png", "image/png")
    assert res["modality"] == "image"
    assert res["details"]["width"] == 32

    with pytest.raises(UploadValidationError) as exc:
        validate_upload_bytes(png, "invoice.pdf", "application/pdf")
    assert exc.value.code == "extension_mismatch"

    with pytest.raises(UploadValidationError) as exc2:
        validate_upload_bytes(b"not an image", "fake.png", "image/png")
    assert exc2.value.code == "invalid_content"


def test_size_dimension_and_private_storage_isolation(tmp_path: Path) -> None:
    big_png = _png_bytes(64, 64)
    with pytest.raises(UploadValidationError) as exc:
        validate_upload_bytes(big_png, "big.png", limits=MultimodalLimits(max_image_width=32, max_image_height=32))
    assert exc.value.code == "image_too_large"

    store = PrivateFileStore(base_dir=tmp_path)
    meta = store.save(big_png, customer_id="cust_001", modality="image", extension=".png", mime_type="image/png")
    assert store.read_bytes(meta.file_id, customer_id="cust_001")[1] == big_png

    with pytest.raises(StorageAccessError) as exc2:
        store.read_bytes(meta.file_id, customer_id="cust_002")
    assert exc2.value.status_code == 403

    # Retention expiry
    exp_meta = store.save(big_png, customer_id="cust_001", modality="image", extension=".png", mime_type="image/png", retention_seconds=0.01)
    time.sleep(0.05)
    with pytest.raises(StorageAccessError) as exc3:
        store.get_meta(exp_meta.file_id, customer_id="cust_001")
    assert exc3.value.code == "expired"

    # Malware hook rejects EICAR string
    eicar = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    with pytest.raises(StorageAccessError) as exc4:
        store.save(eicar, customer_id="cust_001", modality="text", extension=".txt", mime_type="text/plain")
    assert exc4.value.code == "malware_detected"
