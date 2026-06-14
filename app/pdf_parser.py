"""PDF text extraction with a soft dependency on PyMuPDF.

We use PyMuPDF (the ``fitz`` import) as the primary extractor. If it is
not installed we still want the rest of the project to be importable,
so importing this module never raises. ``extract_text_from_pdf`` will
raise a clear ``RuntimeError`` if PyMuPDF is missing at call time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

try:  # pragma: no cover - import shim
    import fitz  # type: ignore[import-not-found]

    _HAS_FITZ = True
except Exception:  # PyMuPDF is the only optional dep we treat like this
    fitz = None  # type: ignore[assignment]
    _HAS_FITZ = False


class PDFParseError(RuntimeError):
    """Raised when a PDF cannot be parsed."""


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract plain text from a PDF file.

    Parameters
    ----------
    pdf_path:
        Absolute or relative path to a readable PDF file.

    Returns
    -------
    str
        Concatenated page text, separated by blank lines.

    Raises
    ------
    FileNotFoundError
        If ``pdf_path`` does not exist.
    PDFParseError
        If the file is not a PDF or extraction yields no text.
    """
    if not _HAS_FITZ:
        raise PDFParseError(
            "PyMuPDF (fitz) is not installed. Install it with: pip install PyMuPDF"
        )

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not path.is_file():
        raise PDFParseError(f"PDF path is not a file: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        raise PDFParseError(f"File does not have a .pdf extension: {pdf_path}")

    try:
        doc = fitz.open(str(path))
    except Exception as exc:  # pragma: no cover - depends on file content
        raise PDFParseError(f"Cannot open PDF: {exc}") from exc

    pages_text: List[str] = []
    try:
        if doc.is_encrypted:
            # Best-effort: try empty password, otherwise bail.
            if not doc.authenticate(""):
                raise PDFParseError("PDF is encrypted and cannot be read without a password")
        for page in doc:
            try:
                text = page.get_text("text")
            except Exception as exc:  # pragma: no cover - rare
                raise PDFParseError(f"Failed to read a page: {exc}") from exc
            if text:
                pages_text.append(text)
    finally:
        doc.close()

    full = "\n\n".join(pages_text).strip()
    if not full:
        raise PDFParseError(
            f"No extractable text in PDF: {pdf_path}. "
            "It may be a scanned image or a broken file."
        )
    return full


def extract_pages_from_pdf(pdf_path: str) -> List[Tuple[int, str]]:
    """Extract text page-by-page. Returns a list of (page_number_1based, text)."""
    if not _HAS_FITZ:
        raise PDFParseError(
            "PyMuPDF (fitz) is not installed. Install it with: pip install PyMuPDF"
        )
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    doc = fitz.open(str(path))
    out: List[Tuple[int, str]] = []
    try:
        for i, page in enumerate(doc, start=1):
            out.append((i, page.get_text("text")))
    finally:
        doc.close()
    return out


# Re-export the section-aware entry points so callers can keep
# importing them from `app.pdf_parser` (the historic surface). Done
# lazily via module-level ``__getattr__`` to break a circular import
# (section_parser imports from this module).
_LAZY_SECTION_EXPORTS = (
    "extract_hyperparameter_candidates",
    "extract_paper_document_from_pdf",
    "extract_tables_from_pdf",
)


def __getattr__(name):  # PEP 562
    if name in _LAZY_SECTION_EXPORTS:
        from . import section_parser  # local import to avoid circular

        value = getattr(section_parser, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'app.pdf_parser' has no attribute {name!r}")
