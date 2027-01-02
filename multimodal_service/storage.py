"""Private server-side file storage with customer isolation, retention & secure deletion."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from multimodal_service.config import DEFAULT_LIMITS, PRIVATE_STORAGE_DIR
from multimodal_service.schemas import StoredFileMeta


class StorageAccessError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 403) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def scan_malware_hook(data: bytes) -> str:
    """Integration point for AV/malware scanning (never claims clean without a real scanner)."""
    # Simple deterministic EICAR test-string check for security testing
    if b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*" in data:
        return "infected_eicar_signature"
    return "not_configured_local_dev"


class PrivateFileStore:
    """Stores uploads outside public directories with server-generated IDs."""

    def __init__(self, base_dir: Path = PRIVATE_STORAGE_DIR) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._meta_file = self.base_dir / "_index.json"
        self._lock = threading.Lock()
        self._index: dict[str, dict[str, Any]] = self._load_index()

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if self._meta_file.exists():
            try:
                return json.loads(self._meta_file.read_text(encoding="utf-8"))
            except ValueError:
                return {}
        return {}

    def _save_index(self) -> None:
        tmp = self._meta_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._index, indent=2), encoding="utf-8")
        tmp.replace(self._meta_file)

    def save(
        self,
        data: bytes,
        *,
        customer_id: str,
        modality: str,
        extension: str,
        mime_type: str,
        details: dict[str, Any] | None = None,
        retention_seconds: float = DEFAULT_LIMITS.retention_seconds,
    ) -> StoredFileMeta:
        scan_status = scan_malware_hook(data)
        if scan_status.startswith("infected"):
            raise StorageAccessError("malware_detected", "Upload rejected by malware scan hook.", 400)

        file_id = f"mm_{uuid.uuid4().hex[:16]}"
        sha = hashlib.sha256(data).hexdigest()
        now = time.time()
        safe_path = (self.base_dir / f"{file_id}{extension}").resolve()
        safe_path.relative_to(self.base_dir)
        safe_path.write_bytes(data)

        meta = StoredFileMeta(
            file_id=file_id,
            customer_id=customer_id,
            modality=modality,  # type: ignore[arg-type]
            extension=extension,
            mime_type=mime_type,
            size_bytes=len(data),
            sha256=sha,
            details=details or {},
            created_at=now,
            expires_at=now + retention_seconds,
            malware_scan_status=scan_status,
        )
        with self._lock:
            self._index[file_id] = meta.model_dump()
            self._save_index()
        return meta

    def get_meta(self, file_id: str, *, customer_id: str) -> StoredFileMeta:
        with self._lock:
            raw = self._index.get(file_id)
        if raw is None:
            raise StorageAccessError("not_found", f"File '{file_id}' not found.", 404)
        meta = StoredFileMeta.model_validate(raw)
        if meta.customer_id != customer_id:
            raise StorageAccessError("forbidden", "Cross-customer file access denied.", 403)
        if meta.expires_at <= time.time():
            self.delete(file_id, customer_id=customer_id)
            raise StorageAccessError("expired", "File has expired per retention policy.", 404)
        return meta

    def read_bytes(self, file_id: str, *, customer_id: str) -> tuple[StoredFileMeta, bytes]:
        meta = self.get_meta(file_id, customer_id=customer_id)
        target = (self.base_dir / f"{meta.file_id}{meta.extension}").resolve()
        target.relative_to(self.base_dir)
        if not target.exists():
            raise StorageAccessError("not_found", "Stored file payload missing.", 404)
        return meta, target.read_bytes()

    def delete(self, file_id: str, *, customer_id: str) -> bool:
        with self._lock:
            raw = self._index.get(file_id)
            if raw is None:
                return False
            if raw.get("customer_id") != customer_id:
                raise StorageAccessError("forbidden", "Cross-customer deletion denied.", 403)
            target = (self.base_dir / f"{file_id}{raw.get('extension', '')}").resolve()
            if target.exists():
                target.unlink()
            self._index.pop(file_id, None)
            self._save_index()
            return True


DEFAULT_FILE_STORE = PrivateFileStore()
