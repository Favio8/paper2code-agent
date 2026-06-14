"""Regression tests for the real-arXiv Transformer sanity fixes.

These tests were added in response to running Paper2Code-Agent end-to-end
on arXiv 1706.03762 ("Attention Is All You Need"). The sanity test
exposed three real bugs:

1. The title heuristic on the Transformer first page picked the
   "Provided proper attribution is provided, Google hereby grants
   permission to" license footer instead of the real title.
2. ``MockPaperExtractor`` labelled the Transformer paper as
   ``"text classification"`` (driven by the catch-all "transformer"
   in the keyword list) instead of ``"machine translation"``.
3. The Reproduction Score evaluator produced a 0.935 / grade A
   report for the MT paper with no acknowledgement that machine
   translation is **outside** the text-classification MVP scope.

The tests below pin the fixes. They run fully offline — no
network, no LLM, no real arXiv download, no HuggingFace dataset.
"""

from __future__ import annotations

import fitz  # PyMuPDF - used by tests only
import pytest

from app.paper_extractor import (
    MockPaperExtractor,
    is_machine_translation_text,
)
from app.pdf_parser import extract_paper_document_from_pdf
from app.reproduction_evaluator import (
    OUT_OF_SCOPE_WARNING,
    SUPPORTED_MVP_TASK_TYPES,
    evaluate_reproduction_project,
    is_supported_mvp_task,
)
from app.schemas import (
    HyperparameterCandidate,
    PaperDocument,
    PaperSection,
)
from app.section_parser import (
    collect_title_candidates_before_abstract,
    guess_title_from_first_page,
    is_boilerplate_block,
    is_boilerplate_line,
    is_likely_title_line,
    normalize_line_for_title,
)


# ---------------------------------------------------------------------------
# 1. title heuristic skips license / proceedings boilerplate
# ---------------------------------------------------------------------------


def test_title_heuristic_skips_license_boilerplate():
    """A first page whose only candidate is the Google license footer
    must return ``None`` rather than a non-title line, and the boilerplate
    classifier must flag the footer as boilerplate.
    """
    lines = [
        "Provided proper attribution is provided, Google hereby grants "
        "permission to",
        "reuse the figures and this preprint in accordance with the terms "
        "of the Creative Commons Attribution License.",
        "31st Conference on Neural Information Processing Systems "
        "(NeurIPS 2017), Long Beach, CA, USA.",
    ]
    assert guess_title_from_first_page(lines) is None
    assert is_boilerplate_line(lines[0]) is True
    assert is_boilerplate_line(lines[1]) is True
    # Conference footer is also rejected as boilerplate.
    assert is_boilerplate_line(lines[2]) is True


# ---------------------------------------------------------------------------
# 2. multi-line title merge (e.g. "Attention Is" + "All You Need")
# ---------------------------------------------------------------------------


def test_title_heuristic_merges_two_line_title():
    """A real first page that has the title split across two lines —
    a recurring layout in older NeurIPS / ICML PDFs — must be merged
    back into a single string.
    """
    lines = [
        "Under review as a conference paper at ICLR 2026",
        "Attention Is",
        "All You Need",
        "Ashish Vaswani, Noam Shazeer, Niki Parmar",
        "Abstract",
        "The dominant sequence transduction models are based on complex "
        "recurrent or convolutional neural networks.",
    ]
    title = guess_title_from_first_page(lines)
    assert title == "Attention Is All You Need"
    # Sanity: a single-line full title also passes.
    assert is_likely_title_line("Attention Is All You Need")
    # And the ICLR "Under review" line is rejected as a non-title.
    assert is_likely_title_line("Under review as a conference paper at ICLR 2026") is False


# ---------------------------------------------------------------------------
# 3. MockPaperExtractor detects machine translation from raw text
# ---------------------------------------------------------------------------


def test_mock_extractor_detects_machine_translation_text():
    """A short paper-like text that mentions machine translation, WMT
    and BLEU must be classified as ``"machine translation"`` with
    ``model_name = "Transformer"`` and a BLEU-aware metrics list.
    """
    text = (
        "Attention Is All You Need\n"
        "We propose a new simple network architecture, the Transformer, "
        "based solely on attention mechanisms, dispensing with recurrence "
        "and convolutions entirely. Experiments on two machine translation "
        "tasks show these models to be superior in quality. We train on WMT "
        "2014 English-German and WMT 2014 English-French translation tasks. "
        "Our models achieve 28.4 BLEU on the WMT 2014 English-to-German "
        "translation task.\n"
    )
    info = MockPaperExtractor().extract(text)
    assert info.task_type == "machine translation"
    assert info.model_name == "Transformer"
    assert "BLEU" in info.metrics
    # Must also tell the truth in the unsupported / unclear parts.
    assert any("machine translation" in u.lower() for u in info.unsupported_or_unclear_parts)
    # The dataset hint should pick up the WMT style name, not just
    # the generic "toy_dataset" fallback.
    assert any("WMT" in d for d in info.dataset)
    # And the text-classification path must NOT fire.
    assert info.task_type != "text classification"


# ---------------------------------------------------------------------------
# 4. MockPaperExtractor.from PaperDocument detects machine translation
# ---------------------------------------------------------------------------


def test_mock_extractor_detects_machine_translation_from_document():
    """The section-aware path (used by /parse-paper-sections and the
    arXiv end-to-end flow) must reach the same MT conclusion when the
    text is supplied via a :class:`PaperDocument`.
    """
    abstract = (
        "We propose the Transformer, based solely on attention, dispensing "
        "with recurrence and convolutions. Experiments on two machine "
        "translation tasks (WMT 2014 English-German and English-French) "
        "show superior BLEU scores."
    )
    doc = PaperDocument(
        title="Attention Is All You Need",
        abstract=abstract,
        raw_text=(
            "Attention Is All You Need\n"
            "Ashish Vaswani, Noam Shazeer, Niki Parmar\n"
            "Abstract\n"
            + abstract
            + "\n1 Introduction\nThe dominant sequence transduction models...\n"
            "BLEU 28.4 on WMT 2014 English-German.\n"
        ),
        sections=[
            PaperSection(name="Abstract", text=abstract, start_page=1, end_page=1),
            PaperSection(
                name="Introduction",
                text="The dominant sequence transduction models are based on "
                "complex recurrent or convolutional neural networks. We propose "
                "the Transformer, a model based solely on attention.",
                start_page=1,
                end_page=1,
            ),
        ],
        candidate_hyperparameters=[
            HyperparameterCandidate(name="optimizer", value="Adam", source="...", confidence=0.8),
        ],
    )
    info = MockPaperExtractor().extract_from_document(doc)
    assert info.task_type == "machine translation"
    assert info.model_name == "Transformer"
    assert "BLEU" in info.metrics
    # The model architecture must not lie about what is actually generated.
    arch = (info.model_architecture or "").lower()
    assert "transformer" in arch
    # And the truth-about-coverage note must be present.
    assert any("machine translation" in u.lower() for u in info.unsupported_or_unclear_parts)


# ---------------------------------------------------------------------------
# 5. Reproduction Score adds out-of-scope warning for non-MVP tasks
# ---------------------------------------------------------------------------


def test_evaluator_adds_out_of_scope_warning_for_machine_translation(tmp_path):
    """Evaluating a generated project whose paper_info declares
    ``"machine translation"`` must produce a summary / score that
    contains the out-of-scope warning string.  The generated project
    only needs to be minimal — we copy a tiny stub so the static
    dimensions still resolve, but the behaviour we care about is the
    warning text.
    """
    project = tmp_path / "fake_mt_project"
    project.mkdir()
    (project / "paper_info.json").write_text(
        '{"title": "Attention Is All You Need", '
        '"task_type": "machine translation", '
        '"model_name": "Transformer", '
        '"model_architecture": "encoder-decoder Transformer", '
        '"dataset": ["WMT 2014 English-German"], '
        '"metrics": ["BLEU"]}',
        encoding="utf-8",
    )
    (project / "configs").mkdir()
    (project / "configs" / "default.yaml").write_text(
        "dataset:\n  source: toy\n  use_huggingface: false\n", encoding="utf-8"
    )
    # Other files are not required for the warning to be emitted.
    score = evaluate_reproduction_project(
        str(project), run_tests=False, run_train=False, run_evaluate=False
    )
    assert OUT_OF_SCOPE_WARNING in (score.summary or "")
    assert any("outside the text-classification MVP scope" in r for r in score.recommendations)
    # The total is not capped (the warning is informational), but it
    # is still in [0, 1].
    assert 0.0 <= score.total_score <= 1.0
    # And the helper says this task is unsupported.
    assert is_supported_mvp_task("machine translation") is False
    # Sanity: the supported set still contains the canonical names.
    assert "text classification" in SUPPORTED_MVP_TASK_TYPES


# ---------------------------------------------------------------------------
# 6. Reproduction Score does NOT add the warning for text classification
# ---------------------------------------------------------------------------


def test_evaluator_no_out_of_scope_warning_for_text_classification(tmp_path):
    """A generated project whose paper_info declares
    ``"text classification"`` must NOT trigger the out-of-scope
    warning — text classification is exactly the supported MVP
    scope.  This is a regression guard for the new branch.
    """
    project = tmp_path / "fake_tc_project"
    project.mkdir()
    (project / "paper_info.json").write_text(
        '{"title": "TextCNN", '
        '"task_type": "text classification", '
        '"model_name": "TextCNN", '
        '"model_architecture": "Conv1d text classifier", '
        '"dataset": ["SST-2"], '
        '"metrics": ["accuracy"]}',
        encoding="utf-8",
    )
    (project / "configs").mkdir()
    (project / "configs" / "default.yaml").write_text(
        "dataset:\n  source: toy\n  use_huggingface: false\n", encoding="utf-8"
    )
    score = evaluate_reproduction_project(
        str(project), run_tests=False, run_train=False, run_evaluate=False
    )
    assert OUT_OF_SCOPE_WARNING not in (score.summary or "")
    assert not any("outside the text-classification MVP scope" in r for r in score.recommendations)
    assert is_supported_mvp_task("text classification") is True
    # Direct helper check: a bare "bleu" without translation context
    # must NOT count as machine translation (BLEU is also a colour).
    assert is_machine_translation_text("we compute bleu on the validation set") is False
    assert is_machine_translation_text(
        "we compute the BLEU score on machine translation outputs"
    ) is True


# ---------------------------------------------------------------------------
# 7. block-aware title extraction: PyMuPDF-split license block
# ---------------------------------------------------------------------------
#
# A second end-to-end run of arXiv 1706.03762 ("Attention Is All You
# Need") via the section-aware parser exposed a block-aware title bug:
# PyMuPDF split the Google license footer into several adjacent lines
# that no individual line in the old single-line boilerplate check
# caught.  The new heuristic must:
#
#   * drop the whole license block (here we use the helper API to
#     bypass the PDF step and pin the regression at the helper level);
#   * pick "Attention Is All You Need" even when the license block is
#     split across 3-4 lines, even when it lives *before* the
#     "31st Conference on NeurIPS 2017" footer, and even when the
#     title is also split across two short lines.


def _build_first_page_pdf(tmp_path, body: str, name: str = "first_page.pdf"):
    """Build a 1-page PDF with the given body text using PyMuPDF.

    Mirrors the helper in tests/test_section_parser.py so that the
    regression test for block-aware title extraction runs against the
    *real* ``extract_paper_document_from_pdf`` entry point — not just
    the in-memory ``guess_title_from_first_page`` helper.
    """
    p = tmp_path / name
    doc = fitz.open()
    page = doc.new_page()
    rect = fitz.Rect(50, 50, 550, 800)
    page.insert_textbox(rect, body, fontsize=11, fontname="helv")
    doc.save(str(p))
    doc.close()
    return p


def test_pdf_first_page_pymupdf_split_license_block(tmp_path):
    """End-to-end: build a 1-page PDF that mimics how PyMuPDF splits
    the arXiv 1706.03762 license footer into several lines, then
    parse it with ``extract_paper_document_from_pdf`` and assert the
    extracted title is the real one and does not contain any
    license / permission / scholarly word.
    """
    body = (
        "31st Conference on Neural Information Processing Systems "
        "(NeurIPS 2017), Long Beach, CA, USA.\n"
        "\n"
        "Provided proper attribution is provided, Google hereby grants "
        "permission to\n"
        "reproduce the tables and figures in this paper solely for use "
        "in journalistic or\n"
        "scholarly work, and all use must include proper attribution to "
        "the authors.\n"
        "\n"
        "Attention Is All You Need\n"
        "\n"
        "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit\n"
        "Llion Jones, Aidan N. Gomez, Lukasz Kaiser\n"
        "Google Brain\n"
        "\n"
        "Abstract\n"
        "\n"
        "The dominant sequence transduction models are based on complex "
        "recurrent or convolutional neural networks that include an "
        "encoder and a decoder.\n"
    )
    pdf_path = _build_first_page_pdf(tmp_path, body)
    doc = extract_paper_document_from_pdf(str(pdf_path))

    # The whole real title must come through.
    assert doc.title == "Attention Is All You Need"
    # None of the license / permission / scholarly tokens should leak
    # into the extracted title.
    title_low = (doc.title or "").lower()
    for forbidden in ("reproduce", "permission", "scholarly", "tables and figures"):
        assert forbidden not in title_low, f"title leaked boilerplate word: {forbidden!r}"
    # And the title must not start with a NeurIPS footer.
    assert not title_low.startswith("31st conference")


def test_pdf_first_page_two_line_title_under_review_footer(tmp_path):
    """ICLR-style submission footer that puts a 2-line title right
    after the footer must still produce the merged title.
    """
    body = (
        "Under review as a conference paper at ICLR 2026\n"
        "\n"
        "Attention Is\n"
        "All You Need\n"
        "\n"
        "Ashish Vaswani, Noam Shazeer, Niki Parmar\n"
        "Google Brain\n"
        "\n"
        "Abstract\n"
        "\n"
        "The dominant sequence transduction models ...\n"
    )
    pdf_path = _build_first_page_pdf(tmp_path, body)
    doc = extract_paper_document_from_pdf(str(pdf_path))
    assert doc.title == "Attention Is All You Need"


def test_pdf_first_page_normal_textcnn_title(tmp_path):
    """A normal first page with a single-line title and an author +
    affiliation line below it must still produce that title, and
    nothing else.
    """
    body = (
        "TextCNN for Sentence Classification\n"
        "\n"
        "John Doe, Jane Doe\n"
        "Stanford University\n"
        "\n"
        "Abstract\n"
        "\n"
        "We present a simple CNN for sentence classification.\n"
    )
    pdf_path = _build_first_page_pdf(tmp_path, body)
    doc = extract_paper_document_from_pdf(str(pdf_path))
    assert doc.title == "TextCNN for Sentence Classification"


def test_pdf_first_page_boilerplate_only_returns_no_title(tmp_path):
    """When the prefix before the Abstract heading is *only* a license
    / permission / scholarly-use block, the title heuristic must
    return ``None`` and the parser warnings must mention that the
    title was not found.
    """
    body = (
        "Provided proper attribution is provided, Google hereby grants "
        "permission to\n"
        "reproduce the tables and figures in this paper solely for use "
        "in journalistic or\n"
        "scholarly work, and all use must include proper attribution "
        "to the authors.\n"
        "\n"
        "Abstract\n"
        "\n"
        "The dominant sequence transduction models ...\n"
    )
    pdf_path = _build_first_page_pdf(tmp_path, body)
    doc = extract_paper_document_from_pdf(str(pdf_path))

    # Title is empty / None.
    assert not doc.title
    # The boilerplate tokens must not appear as a title.
    title_low = (doc.title or "").lower()
    for forbidden in ("reproduce", "permission", "scholarly"):
        assert forbidden not in title_low
    # The parser warnings must tell the operator that the title was
    # not found, not silently accept the license text.
    joined_warnings = " | ".join(doc.warnings or []).lower()
    assert "title" in joined_warnings
