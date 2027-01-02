"""Embedded image extraction helper using PyMuPDF (bounded page count)."""

from __future__ import annotations

from typing import Any


def extract_embedded_images_meta(pdf_bytes: bytes, *, max_pages: int = 10) -> list[dict[str, Any]]:
    import fitz

    out: list[dict[str, Any]] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for idx in range(min(doc.page_count, max_pages)):
            page = doc[idx]
            imgs = page.get_images(full=True)
            for img_idx, img in enumerate(imgs):
                out.append({"page": idx + 1, "image_index": img_idx, "xref": img[0], "width": img[2], "height": img[3]})
    finally:
        doc.close()
    return out
