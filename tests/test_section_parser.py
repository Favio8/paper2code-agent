"""Tests for the section-aware PDF parser and hyperparameter extraction.

These tests build small PDFs in-memory with PyMuPDF and feed them
through ``extract_paper_document_from_pdf``. No external network,
no real LLM.
"""

from __future__ import annotations

import io
from pathlib import Path

import fitz  # PyMuPDF
import pytest

from app.pdf_parser import (
    extract_hyperparameter_candidates,
    extract_paper_document_from_pdf,
    extract_tables_from_pdf,
)
from app.schemas import (
    HyperparameterCandidate,
    PaperDocument,
    PaperSection,
    PaperTable,
)


# ---------------------------------------------------------------------------
# PDF fixture
# ---------------------------------------------------------------------------


SAMPLE_TITLE = "TextCNN for Sentence Classification"

SAMPLE_BODY = """TextCNN for Sentence Classification

Abstract

We present a simple convolutional neural network for sentence-level
classification. The architecture is fast, parameter-efficient and
performs strongly on multiple benchmarks.

Introduction

Sentence classification is a fundamental NLP task. Existing approaches
rely on n-gram features or recurrent encoders.

Model Architecture

Our model embeds tokens, applies parallel Conv1d filters with kernel
sizes 3, 4 and 5, max-pools over time, and projects to a softmax
classifier.

Experiments

We train with Adam optimizer, learning rate 1e-3, batch size 64 for 20
epochs. We evaluate on the MR, SST-2 and TREC datasets.

Conclusion

A small CNN with little tuning reaches competitive accuracy.

References

[1] Kim 2014. Convolutional Neural Networks for Sentence Classification.
"""


def _build_pdf(path: Path, title: str = SAMPLE_TITLE, body: str = SAMPLE_BODY) -> Path:
    """Build a 1-page PDF with the given text using PyMuPDF."""
    doc = fitz.open()
    page = doc.new_page()
    # Use a small font and start near the top of the page.
    rect = fitz.Rect(50, 50, 550, 800)
    # PyMuPDF's insert_textbox handles multi-line text well.
    page.insert_textbox(rect, body, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    return _build_pdf(tmp_path / "sample.pdf")


@pytest.fixture
def headingless_pdf(tmp_path: Path) -> Path:
    return _build_pdf(
        tmp_path / "no_headings.pdf",
        title="Untitled",
        body=(
            "This is a one-paragraph summary with no section headings. "
            "It still talks about Adam and learning rate 5e-4, but it has "
            "no recognisable structure."
        ),
    )


# ---------------------------------------------------------------------------
# extract_paper_document_from_pdf
# ---------------------------------------------------------------------------


def test_extract_paper_document_returns_dataclass(sample_pdf: Path):
    doc = extract_paper_document_from_pdf(str(sample_pdf))
    assert isinstance(doc, PaperDocument)
    assert doc.raw_text and len(doc.raw_text) > 100
    assert doc.title is not None
    assert doc.abstract is not None
    assert isinstance(doc.sections, list)
    assert isinstance(doc.tables, list)
    assert isinstance(doc.candidate_hyperparameters, list)
    assert isinstance(doc.warnings, list)


def test_title_contains_textcnn(sample_pdf: Path):
    doc = extract_paper_document_from_pdf(str(sample_pdf))
    assert "TextCNN" in (doc.title or "")


def test_abstract_non_empty(sample_pdf: Path):
    doc = extract_paper_document_from_pdf(str(sample_pdf))
    assert doc.abstract
    # We seeded the abstract with the keyword 'convolutional'.
    assert "convolutional" in doc.abstract.lower()


def test_sections_include_key_names(sample_pdf: Path):
    doc = extract_paper_document_from_pdf(str(sample_pdf))
    names = {s.name for s in doc.sections}
    # Canonical mappings ensure Abstract / Introduction / Model / Experiments / Conclusion / References
    for needle in ("Abstract", "Introduction", "Model Architecture", "Experiments", "Conclusion", "References"):
        assert needle in names, f"missing section: {needle}; got {names}"


def test_sections_have_text_and_pages(sample_pdf: Path):
    doc = extract_paper_document_from_pdf(str(sample_pdf))
    assert doc.sections, "no sections detected"
    for s in doc.sections:
        assert isinstance(s, PaperSection)
        assert s.text.strip()
        # We only have a 1-page PDF, so every section lives on page 1.
        assert s.start_page == 1
        assert s.end_page == 1


def test_hyperparameter_candidates_found(sample_pdf: Path):
    doc = extract_paper_document_from_pdf(str(sample_pdf))
    by_name = {c.name: c for c in doc.candidate_hyperparameters}

    assert "optimizer" in by_name
    assert "Adam" in by_name["optimizer"].value

    assert "learning_rate" in by_name
    assert "1e-3" in by_name["learning_rate"].value.lower() or "0.001" in by_name["learning_rate"].value.lower()

    assert "batch_size" in by_name
    assert by_name["batch_size"].value == "64"

    assert "epochs" in by_name
    assert by_name["epochs"].value == "20"

    # Source should be a short snippet, not the whole text.
    for c in doc.candidate_hyperparameters:
        assert 0 < len(c.source) <= 400
        assert 0.0 <= c.confidence <= 1.0


def test_hyperparameter_from_experiments_section_higher_confidence(sample_pdf: Path):
    doc = extract_paper_document_from_pdf(str(sample_pdf))
    # The 'Experiments' section is high-signal; candidates coming from
    # there should have confidence >= 0.7.
    exp_section = next((s for s in doc.sections if s.name == "Experiments"), None)
    assert exp_section is not None
    high = [
        c
        for c in doc.candidate_hyperparameters
        if c.source and "Adam" in c.source
    ]
    assert high, "Adam should appear as a candidate"
    # The Experiments-sourced one is preferred over a full-text duplicate.
    best = max(high, key=lambda c: c.confidence)
    assert best.confidence >= 0.7


def test_headingless_pdf_does_not_crash(headingless_pdf: Path):
    doc = extract_paper_document_from_pdf(str(headingless_pdf))
    assert isinstance(doc, PaperDocument)
    assert doc.raw_text  # raw text still extracted
    # Sections may be empty, that's fine. The candidates from full_text
    # fallback should still find at least one hp.
    if not doc.sections:
        assert any("no section headings" in w for w in doc.warnings)
    by_name = {c.name: c for c in doc.candidate_hyperparameters}
    assert "learning_rate" in by_name


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_paper_document_from_pdf(str(tmp_path / "no_such.pdf"))


def test_non_pdf_extension_raises(tmp_path: Path):
    p = tmp_path / "note.txt"
    p.write_text("hello")
    from app.pdf_parser import PDFParseError

    with pytest.raises(PDFParseError):
        extract_paper_document_from_pdf(str(p))


def test_empty_pdf_raises_or_warns(tmp_path: Path):
    """A PDF that has no extractable text should surface a clear error."""
    from app.pdf_parser import PDFParseError

    # Build a 1-page PDF with a tiny invisible character.
    p = tmp_path / "empty.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(p))
    doc.close()
    with pytest.raises(PDFParseError):
        extract_paper_document_from_pdf(str(p))


# ---------------------------------------------------------------------------
# extract_hyperparameter_candidates direct tests
# ---------------------------------------------------------------------------


def test_extract_hp_candidates_direct():
    text = (
        "We use Adam optimizer, learning rate 1e-3, batch size 64 for 20 "
        "epochs, with dropout 0.5 and weight decay 1e-4."
    )
    cands = extract_hyperparameter_candidates(text)
    by_name = {c.name: c.value for c in cands}
    assert by_name.get("optimizer") == "Adam"
    assert by_name.get("learning_rate") in {"1e-3", "0.001"}
    assert by_name.get("batch_size") == "64"
    assert by_name.get("epochs") == "20"
    assert by_name.get("dropout") in {"0.5"}
    assert by_name.get("weight_decay") in {"1e-4", "0.0001"}


def test_extract_hp_candidates_no_match_returns_empty():
    cands = extract_hyperparameter_candidates("This paragraph has no hyperparameters.")
    assert cands == []


def test_extract_hp_candidates_section_aware_confidence():
    text = "Adam optimizer, learning rate 1e-3"
    sections = [
        PaperSection(name="Experiments", text=text, start_page=1, end_page=1),
    ]
    cands_full = extract_hyperparameter_candidates(text)
    cands_with_sec = extract_hyperparameter_candidates(text, sections=sections)
    # Same set of (name, value), but section-aware version has higher
    # confidence on the section-sourced candidate.
    by_name_full = {c.name: c for c in cands_full}
    by_name_sec = {c.name: c for c in cands_with_sec}
    assert by_name_sec["optimizer"].confidence >= by_name_full["optimizer"].confidence


# ---------------------------------------------------------------------------
# extract_tables_from_pdf (best-effort; pdfplumber is in requirements)
# ---------------------------------------------------------------------------


def test_extract_tables_returns_list(sample_pdf: Path):
    tables = extract_tables_from_pdf(str(sample_pdf))
    # We did not embed tables in the fixture, so this should be [].
    # The function should never raise.
    assert isinstance(tables, list)
