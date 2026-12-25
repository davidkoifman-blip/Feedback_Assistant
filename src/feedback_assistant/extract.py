"""Text from an uploaded file: PDF (text layer only), TXT or MD. No OCR."""

from __future__ import annotations

import io
import re


class ExtractionError(ValueError):
    """The file gave no usable text (scan, empty file, unknown format)."""


MIN_LETTERS = 50  # fewer letters than this: treat as a scan or an empty file


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        text = _pdf_text(data)
    elif name.endswith((".txt", ".md")):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ExtractionError("text file is not UTF-8") from None
    else:
        raise ExtractionError("supported formats: .pdf, .txt, .md")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if sum(ch.isalpha() for ch in text) < MIN_LETTERS:
        raise ExtractionError(
            "no text layer found (scan or empty file); OCR is out of scope"
        )
    return text


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except (PdfReadError, ValueError, KeyError):
        raise ExtractionError("cannot read PDF") from None
