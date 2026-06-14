"""Tests for the paper extractor."""

from __future__ import annotations

import pytest

from app.paper_extractor import (
    ClaudePaperExtractor,
    MockPaperExtractor,
    extract_paper_info,
    get_extractor,
)
from app.schemas import PaperInfo


SAMPLE_TEXT = """
Convolutional Neural Networks for Sentence Classification

Abstract

We report on a series of experiments with convolutional neural networks
(CNNs) trained on top of pre-trained word vectors for sentence-level
classification tasks. We show that a simple CNN with little hyperparameter
tuning and static vectors achieves excellent results on multiple benchmarks.

Introduction

...

We evaluate our model TextCNN on the MR, SST-2 and TREC datasets, reporting
accuracy and F1 as evaluation metrics.
"""


def test_mock_extractor_returns_paper_info():
    info = MockPaperExtractor().extract(SAMPLE_TEXT)
    assert isinstance(info, PaperInfo)
    assert info.task_type == "text classification"
    assert info.model_name == "TextCNN"
    assert "MR" in info.dataset or "SST-2" in info.dataset or "TREC" in info.dataset
    assert "accuracy" in info.metrics
    assert info.epochs is not None and info.batch_size is not None
    assert info.learning_rate is not None
    # Even if extraction is weak, we still record some assumptions / limits.
    assert isinstance(info.reproduction_assumptions, list)
    assert isinstance(info.unsupported_or_unclear_parts, list)


def test_mock_extractor_handles_empty_text():
    info = MockPaperExtractor().extract("")
    assert isinstance(info, PaperInfo)
    # Should not crash, defaults are filled in.
    assert info.task_type  # non-empty default
    assert info.model_name  # non-empty default


def test_get_extractor_default_is_mock(monkeypatch):
    monkeypatch.delenv("PAPER2CODE_EXTRACTOR", raising=False)
    ext = get_extractor()
    assert isinstance(ext, MockPaperExtractor)


def test_get_extractor_unknown_raises():
    with pytest.raises(ValueError):
        get_extractor("not-a-real-extractor")


def test_extract_paper_info_convenience():
    info = extract_paper_info(SAMPLE_TEXT)
    assert info.model_name == "TextCNN"


def test_claude_extractor_requires_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ext = ClaudePaperExtractor(api_key=None)
    with pytest.raises(RuntimeError):
        ext.extract(SAMPLE_TEXT)
