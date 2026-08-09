"""Small PDF-to-text adapter for the playground upload endpoint."""
from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader


def extract_pdf_text(data: bytes, filename: str = "upload.pdf") -> str:
    if len(data) > 15 * 1024 * 1024:
        raise ValueError(f"{filename} is larger than the 15 MB upload limit")
    try:
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise ValueError(f"Could not extract text from {filename}: {exc}") from exc
    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise ValueError(
            f"{filename} did not contain extractable text. Scanned PDFs need OCR first."
        )
    return text
