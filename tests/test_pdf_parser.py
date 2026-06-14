"""Tests for app.pdf_parser.

These tests use a tiny in-memory PDF (1 page, 1 short text line) so
they do not need any external fixtures. If PyMuPDF is not installed,
the tests that require it are skipped.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from app.pdf_parser import PDFParseError, extract_text_from_pdf


pytestmark = pytest.mark.pdf


def _make_minimal_pdf(text: str = "Hello Paper2Code world") -> bytes:
    """Build a minimal valid 1-page PDF with the given text on it."""
    # We hand-build a tiny PDF that PyMuPDF can open. This avoids any
    # dependency on reportlab or any other PDF library.
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
    stream = content.encode("latin-1")
    objects = []

    # 1: Catalog
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    # 2: Pages
    objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    # 3: Page
    objects.append(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    )
    # 4: Content stream
    objects.append(
        b"4 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream + b"\nendstream\nendobj\n"
    )
    # 5: Font
    objects.append(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_offset = buf.tell()
    buf.write(b"xref\n0 6\n0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n")
    buf.write(f"{xref_offset}\n".encode("ascii"))
    buf.write(b"%%EOF\n")
    return buf.getvalue()


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    p = tmp_path / "sample.pdf"
    p.write_bytes(_make_minimal_pdf("TextCNN for Sentence Classification"))
    return p


def test_extract_text_from_valid_pdf(sample_pdf: Path):
    try:
        text = extract_text_from_pdf(str(sample_pdf))
    except PDFParseError as exc:
        if "PyMuPDF" in str(exc):
            pytest.skip("PyMuPDF not installed")
        raise
    assert "TextCNN" in text
    assert len(text) > 0


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf(str(tmp_path / "does_not_exist.pdf"))


def test_wrong_extension(tmp_path: Path):
    p = tmp_path / "note.txt"
    p.write_text("hello")
    with pytest.raises(PDFParseError):
        extract_text_from_pdf(str(p))
