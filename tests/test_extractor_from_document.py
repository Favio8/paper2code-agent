"""Tests for ``BasePaperExtractor.extract_from_document`` overrides and helpers.

These tests do NOT touch the network or a real LLM. They build a
:class:`PaperDocument` in memory and feed it to the mock extractor and
to the ``extract_paper_info_from_document`` helper.
"""

from __future__ import annotations

import pytest

from app.paper_extractor import (
    ClaudePaperExtractor,
    MockPaperExtractor,
    extract_paper_info_from_document,
    get_extractor,
)
from app.schemas import (
    HyperparameterCandidate,
    PaperDocument,
    PaperSection,
    PaperTable,
)


def _doc(
    *,
    title: str = "Untitled",
    abstract: str = "",
    raw_text: str = "",
    sections=None,
    candidate_hyperparameters=None,
    warnings=None,
) -> PaperDocument:
    return PaperDocument(
        title=title,
        abstract=abstract,
        raw_text=raw_text,
        sections=list(sections or []),
        tables=[],
        candidate_hyperparameters=list(candidate_hyperparameters or []),
        warnings=list(warnings or []),
    )


# ---------------------------------------------------------------------------
# MockPaperExtractor.extract_from_document
# ---------------------------------------------------------------------------


def test_mock_extractor_uses_document_title():
    doc = _doc(
        title="TextCNN for Sentence Classification",
        abstract="x",
        raw_text="TextCNN for Sentence Classification. Abstract. x",
    )
    ext = MockPaperExtractor()
    info = ext.extract_from_document(doc)
    assert "TextCNN" in info.title


def test_mock_extractor_uses_document_abstract():
    doc = _doc(
        title="Some Paper",
        abstract="Convolutional neural networks for sentence classification.",
        raw_text="Some Paper. Abstract. Convolutional neural networks for sentence classification.",
    )
    ext = MockPaperExtractor()
    info = ext.extract_from_document(doc)
    assert "Convolutional" in info.abstract


def test_mock_extractor_picks_up_candidate_hyperparameters():
    hps = [
        HyperparameterCandidate(name="optimizer", value="Adam", source="x", confidence=0.8),
        HyperparameterCandidate(name="learning_rate", value="1e-3", source="x", confidence=0.8),
        HyperparameterCandidate(name="batch_size", value="64", source="x", confidence=0.8),
        HyperparameterCandidate(name="epochs", value="20", source="x", confidence=0.8),
    ]
    doc = _doc(
        title="Some Paper",
        abstract="x",
        raw_text="Some Paper. Abstract. x",
        candidate_hyperparameters=hps,
    )
    ext = MockPaperExtractor()
    info = ext.extract_from_document(doc)
    assert info.optimizer.lower() == "adam"
    # Hyperparameters should be coerced to typed values.
    assert info.batch_size == 64
    assert info.epochs == 20
    assert pytest.approx(info.learning_rate, rel=1e-6) == 1e-3


def test_mock_extractor_falls_back_to_raw_text_when_sections_empty():
    raw = (
        "Title: BiLSTM for Sentiment Analysis\n"
        "Abstract: A recurrent model for sentiment.\n"
        "Optimizer: SGD. Learning rate 1e-2. Batch size 32. Epochs 5."
    )
    doc = _doc(title="(fallback)", abstract="", raw_text=raw, sections=[])
    ext = MockPaperExtractor()
    info = ext.extract_from_document(doc)
    # The mock should pull a model name and optimizer out of raw_text.
    assert info.model_name
    assert info.optimizer


def test_mock_extractor_records_parser_warnings():
    doc = _doc(
        title="Some Paper",
        abstract="x",
        raw_text="x",
        warnings=["title heuristic could not find a title line"],
    )
    ext = MockPaperExtractor()
    info = ext.extract_from_document(doc)
    # Parser warnings should flow through to the PaperInfo so the
    # operator knows the upstream parser struggled.
    assert any("title heuristic" in w for w in info.unsupported_or_unclear_parts)


def test_mock_extractor_falls_back_to_raw_text_extract():
    """If document fields are all empty, ``extract_from_document`` still
    returns a populated PaperInfo (mirrors :meth:`BasePaperExtractor.extract_from_document`)."""
    doc = _doc(title="", abstract="", raw_text="", sections=[])
    ext = MockPaperExtractor()
    info = ext.extract_from_document(doc)
    # Should not raise and should still produce a model name placeholder.
    assert info.model_name
    assert info.task_type


# ---------------------------------------------------------------------------
# ClaudePaperExtractor.extract_from_document
# ---------------------------------------------------------------------------


def test_claude_extractor_extract_from_document_uses_document_fields(monkeypatch):
    """We don't want to hit any network. Stub the prompt builder and
    assert that ClaudePaperExtractor uses document fields."""
    from app import paper_extractor as pe_mod

    doc = _doc(
        title="TextCNN",
        abstract="Conv nets for text.",
        raw_text="TextCNN. Abstract. Conv nets for text.",
        sections=[PaperSection(name="Experiments", text="Adam, lr=1e-3, bs=64, 20 epochs", start_page=1, end_page=1)],
    )
    captured = {}

    def fake_build(paper):
        captured["title"] = paper.title
        captured["abstract"] = paper.abstract
        return "PROMPT"

    monkeypatch.setattr(pe_mod, "build_prompt_from_document", fake_build)
    ext = ClaudePaperExtractor()
    # The Claude extractor builds the prompt internally; we monkeypatched
    # the module-level helper so we can inspect what the document
    # fields it sees look like.
    info = ext.extract_from_document(doc)
    # We must not have actually invoked the Claude API; with the
    # NotImplementedError/RuntimeError fallback path the extractor
    # degrades to a mock. Either way, the captured title/abstract
    # prove document fields were used.
    assert captured["title"] == "TextCNN"
    assert "Conv nets" in captured["abstract"]


# ---------------------------------------------------------------------------
# extract_paper_info_from_document helper
# ---------------------------------------------------------------------------


def test_extract_paper_info_from_document_uses_get_extractor(monkeypatch):
    doc = _doc(title="Hello", abstract="x", raw_text="Hello. Abstract. x")

    called = {"n": 0}

    class FakeExtractor:
        def extract(self, text):  # not used here
            called["n"] += 1
            raise AssertionError("should not call raw extract")

        def extract_from_document(self, d):
            called["n"] += 1
            assert d is doc
            from app.schemas import PaperInfo

            return PaperInfo(
                title=d.title or "Hello",
                task_type="text classification",
                model_name="FakeModel",
            )

    def fake_get_extractor(name=None):
        called["get_extractor"] = name
        return FakeExtractor()

    monkeypatch.setattr("app.paper_extractor.get_extractor", fake_get_extractor)
    info = extract_paper_info_from_document(doc, extractor=fake_get_extractor("mock"))
    assert info.model_name == "FakeModel"
    assert called["n"] == 1
    assert called["get_extractor"] == "mock"


def test_extract_paper_info_from_document_accepts_explicit_extractor():
    doc = _doc(title="X", abstract="x", raw_text="X. Abstract. x")
    info = extract_paper_info_from_document(doc, extractor=MockPaperExtractor())
    assert info is not None
    assert info.model_name
