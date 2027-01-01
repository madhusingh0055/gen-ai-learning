"""Document loaders for PDF, Markdown, plain text, and JSON files.

Key concepts for learning:
- Text extraction differs by format:
  - PDF stores positioned glyphs/pages rather than clean paragraphs; `pypdf`
    reconstructs page text, so page numbers matter for citations.
  - Markdown/TXT are already UTF-8 text; Markdown also encodes heading levels.
  - JSON holds structured records that we serialize into readable text.
- Scanned PDFs:
  - Image-only PDFs return empty text from `pypdf` and require OCR (not
    implemented in this session—we report it clearly instead).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".json"}

DEFAULT_CATEGORY_MAP = {
    "refund_policy.pdf": "refund",
    "subscription_policy.md": "subscription",
    "troubleshooting.txt": "technical",
    "billing_policy.md": "billing",
    "account_policy.md": "account",
    "product_features.md": "features",
}


class DocumentLoadError(ValueError):
    """Raised for unsupported, empty, corrupted, or scanned-without-OCR files."""


def _make_record(
    *,
    document_id: str,
    filename: str,
    file_type: str,
    content: str,
    page_number: int | None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "filename": filename,
        "file_type": file_type,
        "page_number": page_number,
        "content": content,
        "metadata": metadata or {},
    }


def _load_pdf(path: Path, document_id: str, category: str) -> list[dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError("pypdf is not installed. Run pip install pypdf.") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Corrupted or unreadable PDF '{path.name}': {exc}") from exc

    if len(reader.pages) == 0:
        raise DocumentLoadError(f"PDF '{path.name}' contains no pages.")

    records: list[dict[str, Any]] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            raise DocumentLoadError(
                f"Failed extracting text from page {page_idx} of '{path.name}': {exc}"
            ) from exc
        if text:
            records.append(
                _make_record(
                    document_id=document_id,
                    filename=path.name,
                    file_type="pdf",
                    content=text,
                    page_number=page_idx,
                    metadata={"category": category, "total_pages": len(reader.pages)},
                )
            )

    if not records:
        raise DocumentLoadError(
            f"PDF '{path.name}' has no extractable text (possibly a scanned PDF; OCR is required)."
        )
    return records


def _load_text_like(
    path: Path,
    document_id: str,
    file_type: str,
    category: str,
) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(f"Invalid UTF-8 encoding in '{path.name}': {exc}") from exc
    except OSError as exc:
        raise DocumentLoadError(f"Unable to read '{path.name}': {exc}") from exc

    if not text.strip():
        raise DocumentLoadError(f"Document '{path.name}' is empty.")

    return [
        _make_record(
            document_id=document_id,
            filename=path.name,
            file_type=file_type,
            content=text,
            page_number=None,
            metadata={"category": category},
        )
    ]


def _load_json(path: Path, document_id: str, category: str) -> list[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DocumentLoadError(f"Corrupted or invalid JSON '{path.name}': {exc}") from exc

    if not raw:
        raise DocumentLoadError(f"JSON document '{path.name}' is empty.")

    if isinstance(raw, list):
        records: list[dict[str, Any]] = []
        for idx, item in enumerate(raw, start=1):
            if isinstance(item, dict):
                text = (
                    f"{item.get('title', '')}\n{item.get('content', '')}".strip()
                    if "content" in item
                    else json.dumps(item, ensure_ascii=False)
                )
                item_cat = str(item.get("category", category))
                item_id = str(item.get("id", f"{document_id}-{idx}"))
            else:
                text = str(item).strip()
                item_cat = category
                item_id = f"{document_id}-{idx}"
            if text:
                records.append(
                    _make_record(
                        document_id=item_id,
                        filename=path.name,
                        file_type="json",
                        content=text,
                        page_number=None,
                        metadata={"category": item_cat},
                    )
                )
        if not records:
            raise DocumentLoadError(f"JSON document '{path.name}' contains no readable text.")
        return records

    text = json.dumps(raw, indent=2, ensure_ascii=False)
    return [
        _make_record(
            document_id=document_id,
            filename=path.name,
            file_type="json",
            content=text,
            page_number=None,
            metadata={"category": category},
        )
    ]


def load_document(
    file_path: str | Path,
    *,
    document_id: str | None = None,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Load a PDF, Markdown, TXT, or JSON file into normalized document records."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"File not found: '{path}'.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    doc_id = (document_id or path.stem.upper()).strip()
    cat = (category or DEFAULT_CATEGORY_MAP.get(path.name, "general")).strip()

    if ext == ".pdf":
        return _load_pdf(path, doc_id, cat)
    if ext == ".md":
        return _load_text_like(path, doc_id, "md", cat)
    if ext == ".txt":
        return _load_text_like(path, doc_id, "txt", cat)
    return _load_json(path, doc_id, cat)
