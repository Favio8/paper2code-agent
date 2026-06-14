"""Regression tests for model-detection priority in ``MockPaperExtractor``.

Background
----------

The rule-based ``MockPaperExtractor`` used to scan the *whole* paper
text for keywords like ``"bert"`` / ``"transformer"`` / ``"textcnn"``
and pick the first hit.  This meant a real Kim 2014 ("Convolutional
Neural Networks for Sentence Classification") PDF — whose
Related-Work / Future-Work section happens to mention BERT — was
mis-labelled as a BERT paper.

These tests pin the new priority:

1. Title patterns (e.g. ``"Convolutional Neural Networks for Sentence
   Classification"``) win first.
2. Abstract + primary sections (Method / Architecture / Experiments)
   win next.
3. Related Work / References are weak fallback only.

Tests run fully offline — no network, no LLM, no real arXiv PDF, no
HuggingFace download.
"""

from __future__ import annotations

from app.paper_extractor import (
    MockPaperExtractor,
    _detect_model_name,
    _split_primary_and_related,
)
from app.schemas import (
    HyperparameterCandidate,
    PaperDocument,
    PaperSection,
)


# ---------------------------------------------------------------------------
# 1. Kim 2014 title + related work BERT must NOT win.
# ---------------------------------------------------------------------------


def test_kim_2014_title_wins_over_related_work_bert():
    """A fake Kim 2014 body whose Related Work mentions BERT must
    still resolve to ``"TextCNN"`` (or contain "CNN") and never to
    ``"BERT"``.
    """
    text = (
        "Convolutional Neural Networks for Sentence Classification\n"
        "\n"
        "Yoon Kim\n"
        "\n"
        "Abstract\n"
        "\n"
        "We report on a series of experiments with convolutional "
        "neural networks for sentence classification.\n"
        "\n"
        "1 Introduction\n"
        "We present a convolutional neural network (CNN) for sentence "
        "classification that achieves strong results on multiple "
        "benchmarks.\n"
        "\n"
        "2 Model\n"
        "The model uses one layer of convolution with multiple filter "
        "widths and max-over-time pooling.\n"
        "\n"
        "3 Related Work\n"
        "Recent work has explored BERT and Transformer-based sentence "
        "encoders. Devlin et al. BERT: Pre-training of Deep "
        "Bidirectional Transformers for Language Understanding. 2018.\n"
        "\n"
        "4 References\n"
        "Devlin J. BERT. 2018. Vaswani A. Attention Is All You Need. 2017.\n"
    )
    info = MockPaperExtractor().extract(text)
    name = (info.model_name or "").lower()
    assert "cnn" in name, f"expected CNN in model_name, got {info.model_name!r}"
    assert info.model_name != "BERT", (
        f"Related-work BERT should not become the main model, got {info.model_name!r}"
    )


# ---------------------------------------------------------------------------
# 2. extract_from_document with Related Work / References BERT
# ---------------------------------------------------------------------------


def test_kim_2014_via_paper_document_with_related_work_bert():
    """A ``PaperDocument`` with title = Kim 2014 and a Related Work
    section that mentions BERT must still resolve to ``"TextCNN"``.
    The unsupported / unclear parts must not claim the main model is
    BERT.
    """
    doc = PaperDocument(
        title="Convolutional Neural Networks for Sentence Classification",
        abstract=(
            "We present a convolutional neural network for sentence "
            "classification. The model uses multiple filter widths and "
            "max-over-time pooling."
        ),
        raw_text=(
            "Convolutional Neural Networks for Sentence Classification\n"
            "Yoon Kim\n"
            "Abstract\n"
            "We present a convolutional neural network for sentence classification.\n"
            "1 Introduction\n"
            "A convolutional neural network for sentence classification.\n"
            "2 Model\n"
            "One layer of convolution with multiple filter widths and max-over-time pooling.\n"
            "3 Related Work\n"
            "BERT, RoBERTa, Transformer-based encoders have been proposed.\n"
            "4 References\n"
            "Devlin J. BERT. 2018.\n"
        ),
        sections=[
            PaperSection(
                name="Abstract",
                text=(
                    "We present a convolutional neural network for sentence "
                    "classification. The model uses multiple filter widths "
                    "and max-over-time pooling."
                ),
                start_page=1,
                end_page=1,
            ),
            PaperSection(
                name="1 Introduction",
                text=(
                    "A convolutional neural network for sentence classification. "
                    "We use word vectors initialised from a pre-trained set."
                ),
                start_page=1,
                end_page=1,
            ),
            PaperSection(
                name="2 Model",
                text=(
                    "One layer of convolution with multiple filter widths "
                    "and max-over-time pooling over the resulting feature maps."
                ),
                start_page=1,
                end_page=1,
            ),
            PaperSection(
                name="3 Related Work",
                text=(
                    "BERT, RoBERTa, Transformer-based encoders have been proposed "
                    "for sentence classification by other authors."
                ),
                start_page=1,
                end_page=1,
            ),
            PaperSection(
                name="4 References",
                text="Devlin J. BERT. 2018. Vaswani A. Attention Is All You Need. 2017.",
                start_page=1,
                end_page=1,
            ),
        ],
        candidate_hyperparameters=[
            HyperparameterCandidate(name="optimizer", value="Adadelta", source="...", confidence=0.7),
        ],
    )
    info = MockPaperExtractor().extract_from_document(doc)
    assert info.model_name == "TextCNN", (
        f"expected TextCNN, got {info.model_name!r}"
    )
    joined = " | ".join(info.unsupported_or_unclear_parts or []).lower()
    assert "bert" not in joined or "textcnn" in joined, (
        f"unsupported parts wrongly flag BERT as the main model: {info.unsupported_or_unclear_parts!r}"
    )


# ---------------------------------------------------------------------------
# 3. Real BERT paper still resolves to BERT.
# ---------------------------------------------------------------------------


def test_real_bert_paper_still_resolves_to_bert():
    text = (
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding\n"
        "\n"
        "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova\n"
        "\n"
        "Abstract\n"
        "\n"
        "We introduce a new language representation model called BERT, "
        "which stands for Bidirectional Encoder Representations from "
        "Transformers. We propose BERT to pre-train deep bidirectional "
        "representations from unlabeled text.\n"
        "\n"
        "1 Introduction\n"
        "We use BERT to pre-train a transformer encoder on a large "
        "corpus. Our BERT model achieves state-of-the-art results on "
        "the GLUE benchmark.\n"
    )
    info = MockPaperExtractor().extract(text)
    assert info.model_name == "BERT", (
        f"real BERT paper should still resolve to BERT, got {info.model_name!r}"
    )


def test_real_bert_paper_via_paper_document_still_bert():
    doc = PaperDocument(
        title="BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        abstract=(
            "We introduce BERT, a new language representation model. We "
            "propose BERT to pre-train deep bidirectional representations."
        ),
        raw_text=(
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding\n"
            "Devlin J.\n"
            "Abstract\n"
            "We introduce BERT. We propose BERT to pre-train deep bidirectional representations.\n"
            "1 Introduction\n"
            "Our BERT model achieves state-of-the-art results.\n"
        ),
        sections=[
            PaperSection(
                name="Abstract",
                text=(
                    "We introduce BERT, a new language representation model. "
                    "We propose BERT to pre-train deep bidirectional representations."
                ),
                start_page=1,
                end_page=1,
            ),
            PaperSection(
                name="1 Introduction",
                text="Our BERT model achieves state-of-the-art results on GLUE.",
                start_page=1,
                end_page=1,
            ),
        ],
        candidate_hyperparameters=[],
    )
    info = MockPaperExtractor().extract_from_document(doc)
    assert info.model_name == "BERT"


# ---------------------------------------------------------------------------
# 4. Attention Is All You Need still resolves to Transformer.
# ---------------------------------------------------------------------------


def test_attention_is_all_you_need_still_transformer():
    text = (
        "Attention Is All You Need\n"
        "\n"
        "Ashish Vaswani, Noam Shazeer, Niki Parmar\n"
        "\n"
        "Abstract\n"
        "\n"
        "The dominant sequence transduction models are based on complex "
        "recurrent or convolutional neural networks. We propose the "
        "Transformer, a model based solely on attention. We train on "
        "WMT 2014 English-German.\n"
        "\n"
        "1 Introduction\n"
        "We propose a new simple network architecture, the Transformer, "
        "based solely on attention mechanisms, dispensing with recurrence "
        "and convolutions entirely.\n"
    )
    info = MockPaperExtractor().extract(text)
    assert info.model_name == "Transformer", (
        f"expected Transformer, got {info.model_name!r}"
    )
    assert info.task_type == "machine translation"


def test_attention_via_paper_document_still_transformer():
    doc = PaperDocument(
        title="Attention Is All You Need",
        abstract=(
            "The Transformer is based solely on attention, dispensing with "
            "recurrence and convolutions. We train on WMT 2014 English-German "
            "and achieve 28.4 BLEU."
        ),
        raw_text=(
            "Attention Is All You Need\n"
            "Vaswani A.\n"
            "Abstract\n"
            "The Transformer is based solely on attention.\n"
            "1 Introduction\n"
            "We propose the Transformer, based solely on attention, dispensing "
            "with recurrence and convolutions entirely.\n"
        ),
        sections=[
            PaperSection(
                name="Abstract",
                text=(
                    "The Transformer is based solely on attention, dispensing "
                    "with recurrence and convolutions."
                ),
                start_page=1,
                end_page=1,
            ),
            PaperSection(
                name="1 Introduction",
                text=(
                    "We propose the Transformer, based solely on attention, "
                    "with multi-head self-attention and an encoder-decoder "
                    "structure."
                ),
                start_page=1,
                end_page=1,
            ),
        ],
        candidate_hyperparameters=[
            HyperparameterCandidate(name="optimizer", value="Adam", source="...", confidence=0.8),
        ],
    )
    info = MockPaperExtractor().extract_from_document(doc)
    assert info.model_name == "Transformer"
    assert info.task_type == "machine translation"


# ---------------------------------------------------------------------------
# 5. BiLSTM not stolen by BERT in related work.
# ---------------------------------------------------------------------------


def test_bilstm_not_stolen_by_related_work_bert():
    text = (
        "Bidirectional LSTM for Text Classification\n"
        "\n"
        "Abstract\n"
        "\n"
        "We use a BiLSTM model with attention for sentence classification. "
        "Our BiLSTM model achieves strong results on multiple benchmarks.\n"
        "\n"
        "1 Introduction\n"
        "We use a BiLSTM model with attention for sentence classification.\n"
        "\n"
        "2 Related Work\n"
        "BERT and Transformer-based encoders have also been explored.\n"
    )
    info = MockPaperExtractor().extract(text)
    name = (info.model_name or "").lower()
    assert "lstm" in name, f"expected LSTM in model_name, got {info.model_name!r}"
    assert info.model_name != "BERT"


# ---------------------------------------------------------------------------
# 6. Plain-text fallback still works when there is no title / abstract.
# ---------------------------------------------------------------------------


def test_plain_text_fallback_textcnn_still_detected():
    """When the caller hands in only text (no title / abstract /
    sections), the plain ``"textcnn"`` keyword in the body must still
    resolve to ``"TextCNN"`` so the existing offline smoke tests keep
    passing.
    """
    text = "This paper proposes a TextCNN model for sentence classification."
    info = MockPaperExtractor().extract(text)
    assert info.model_name == "TextCNN"


def test_plain_text_fallback_bert_when_no_title():
    text = (
        "We propose a new language representation model called BERT. "
        "We use BERT to pre-train deep bidirectional representations."
    )
    info = MockPaperExtractor().extract(text)
    assert info.model_name == "BERT"


# ---------------------------------------------------------------------------
# 7. Helper: _split_primary_and_related puts Related Work into "related".
# ---------------------------------------------------------------------------


def test_split_primary_and_related_isolates_related_work():
    sections = [
        PaperSection(name="Abstract", text="A", start_page=1, end_page=1),
        PaperSection(name="1 Introduction", text="B", start_page=1, end_page=1),
        PaperSection(name="2 Model", text="C", start_page=1, end_page=1),
        PaperSection(name="3 Related Work", text="D", start_page=1, end_page=1),
        PaperSection(name="References", text="E", start_page=1, end_page=1),
        PaperSection(name="Appendix", text="F", start_page=1, end_page=1),
    ]
    primary, related = _split_primary_and_related(sections)
    assert "A" in primary
    assert "B" in primary
    assert "C" in primary
    assert "D" not in primary
    assert "D" in related
    assert "E" in related
    assert "F" in related


# ---------------------------------------------------------------------------
# 8. Helper: _detect_model_name is callable with the new signature.
# ---------------------------------------------------------------------------


def test_detect_model_name_signature_accepts_abstract_and_sections():
    """Direct unit test on the helper: title + abstract + sections
    with BERT in Related Work must still yield TextCNN.
    """
    name = _detect_model_name(
        title="Convolutional Neural Networks for Sentence Classification",
        text_lower="placeholder",
        abstract=(
            "We present a convolutional neural network for sentence "
            "classification. The model uses multiple filter widths and "
            "max-over-time pooling."
        ),
        sections=[
            PaperSection(
                name="Method",
                text=(
                    "One layer of convolution with multiple filter widths "
                    "and max-over-time pooling."
                ),
                start_page=1,
                end_page=1,
            ),
            PaperSection(
                name="Related Work",
                text="BERT and Transformer-based encoders have been proposed.",
                start_page=1,
                end_page=1,
            ),
        ],
    )
    assert name == "TextCNN"
