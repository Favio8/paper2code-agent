"""Extract structured information from a paper's plain text.

The MVP ships a deterministic, rule-based extractor (``MockPaperExtractor``)
that needs no API key. The architecture is intentionally pluggable:
``BasePaperExtractor`` defines the contract, and a real LLM-backed
implementation can be swapped in later (see ``ClaudePaperExtractor``).
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional

from .schemas import HyperparameterCandidate, PaperDocument, PaperInfo
from .utils import first_non_empty_line, truncate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NLP_KEYWORDS = {
    "text classification": [
        "text classification",
        "sentiment analysis",
        "sentiment classification",
    ],
    "text classification": [
        "textcnn",
        "cnn for sentence classification",
    ],
}

# Trigger keywords for machine translation / sequence transduction,
# which is **outside** the text-classification MVP scope.  When any of
# these appear in the lower-cased paper text, the extractor labels the
# task as ``"machine translation"`` so the downstream scorer / report
# can warn that the generated project is a simplified scaffold, not a
# real BLEU reproduction.
_MT_TASK_KEYWORDS: tuple[str, ...] = (
    "machine translation",
    "neural machine translation",
    "sequence transduction",
    "sequence-to-sequence",
    "seq2seq",
    "encoder-decoder model",
    "encoder decoder",
    "english-german",
    "english-french",
    "wmt",
    "bleu score",
)
_MT_MODEL_KEYWORDS: tuple[str, ...] = (
    "transformer",
    "encoder-decoder",
    "seq2seq",
)


def is_machine_translation_text(text_lower: str) -> bool:
    """True if ``text_lower`` mentions machine translation / seq2seq / WMT / BLEU.

    Exposed as a public helper so the reproduction-score evaluator
    and tests can share the same trigger list.
    """
    if not text_lower:
        return False
    low = text_lower.lower()
    if any(kw in low for kw in _MT_TASK_KEYWORDS):
        return True
    # The bare word "bleu" alone is too noisy (it is also a colour),
    # so we only treat "bleu" as a strong cue when accompanied by
    # translation-context words.
    if " bleu" in low or low.startswith("bleu") or "bleu score" in low:
        return any(ctx in low for ctx in ("translate", "translation", "transduction", "seq2seq"))
    return False


def _detect_mt_dataset(text_lower: str) -> list[str]:
    """Best-effort WMT dataset name detection for MT papers."""
    if "english-german" in text_lower or "en-de" in text_lower or "en→de" in text_lower:
        return ["WMT 2014 English-German"]
    if "english-french" in text_lower or "en-fr" in text_lower or "en→fr" in text_lower:
        return ["WMT 2014 English-French"]
    if "wmt" in text_lower:
        return ["WMT"]
    return ["toy_dataset"]


def _detect_mt_metrics(text_lower: str) -> list[str]:
    out = []
    if "bleu" in text_lower:
        out.append("BLEU")
    # Always include accuracy as a sanity placeholder — the generated
    # scaffold is a toy training loop, not a real seq2seq eval.
    if not out or "accuracy" not in out:
        out.append("accuracy")
    return out

_DATASET_HINTS = [
    "MR",
    "SST",
    "SST-2",
    "SST-5",
    "IMDB",
    "AG News",
    "AGNews",
    "TREC",
    "Yahoo",
    "Yahoo Answers",
    "20 Newsgroups",
    "20Newsgroups",
    "SNLI",
    "MNLI",
    "CoLA",
    "SQuAD",
    "GLUE",
    "CIFAR-10",
    "CIFAR-100",
    "MNIST",
]

_METRIC_HINTS = ["accuracy", "f1", "precision", "recall", "loss", "bleu", "rouge", "mse", "mae"]


def _detect_task_type(text_lower: str) -> str:
    """Return a coarse task_type label.

    Machine translation / sequence transduction is detected *first*
    so that the Transformer paper ("Attention Is All You Need") is
    not collapsed into the catch-all ``"text classification"`` path
    triggered by the word "transformer".
    """
    if is_machine_translation_text(text_lower):
        return "machine translation"
    for label, kws in _NLP_KEYWORDS.items():
        for kw in kws:
            if kw in text_lower:
                return label
    if any(k in text_lower for k in ["convolutional", "recurrent", "transformer", "lstm"]):
        return "text classification"
    if "image classification" in text_lower or "cnn" in text_lower and "image" in text_lower:
        return "image classification"
    return "unknown"


def _detect_domain(text_lower: str) -> str:
    if any(k in text_lower for k in ["text", "nlp", "sentence", "token", "embedding"]):
        return "nlp"
    if any(k in text_lower for k in ["image", "convolutional", "cnn", "resnet", "vit"]):
        return "cv"
    return "general"


def _extract_abstract(text: str) -> str:
    """Best-effort abstract extraction. Looks for an 'Abstract' heading."""
    pattern = re.compile(
        r"(?is)\babstract\b[\s\-:]*\n?(.*?)(?:\n\s*\n\s*(?:1[\s\.\)]+introduction|introduction|keywords|i\.\s*introduction))",
    )
    m = pattern.search(text)
    if m:
        return m.group(1).strip()
    # Fallback: take the first ~1500 chars
    return text[:1500].strip()


def _extract_title(text: str) -> str:
    """Heuristic title extraction from the first page."""
    # Use the first non-empty line that is short-ish.
    head = text[:2000]
    for line in head.splitlines():
        s = line.strip()
        if not s:
            continue
        if len(s) > 220:
            break
        if len(s) >= 6 and not s.lower().startswith(("arxiv", "abstract", "keywords")):
            return s
    return first_non_empty_line(text) or "Unknown Title"


def _find_datasets(text: str) -> List[str]:
    seen: List[str] = []
    lower = text
    for hint in _DATASET_HINTS:
        if re.search(rf"(?<![A-Za-z]){re.escape(hint)}(?![A-Za-z])", lower, re.IGNORECASE):
            if hint not in seen:
                seen.append(hint)
    return seen


def _find_metrics(text: str) -> List[str]:
    text_lower = text.lower()
    found: List[str] = []
    for m in _METRIC_HINTS:
        if m in text_lower:
            found.append(m)
    return found or ["accuracy"]


_PRIMARY_SECTION_NAMES: tuple[str, ...] = (
    "abstract",
    "introduction",
    "method",
    "methods",
    "model",
    "models",
    "architecture",
    "approach",
    "experiments",
    "experiment",
    "results",
    "training",
    "conclusion",
    "conclusions",
    "evaluation",
)

# Sections that should NOT drive model detection on their own. A bare
# BERT / Transformer / LSTM mention inside these sections is treated
# as a related-work citation, not as the paper's main model.
_RELATED_SECTION_NAMES: tuple[str, ...] = (
    "related work",
    "related works",
    "background",
    "prior work",
    "previous work",
    "literature",
    "literature review",
    "references",
    "reference",
    "bibliography",
    "appendix",
    "appendices",
)


def _classify_section_name(name: str) -> str:
    """Return 'primary' / 'related' / 'other' for a section name.

    Section names in real PDFs are noisy: ``"1 Introduction"``,
    ``"3.1 Related Work"``, ``"References"``, ``"REFERENCES"``,
    ``"A. Appendix"``, etc. We strip a leading numbering prefix
    (``"<digit>(.<digit>)* "``) before matching.
    """
    n = (name or "").strip().lower()
    if not n:
        return "other"
    # Strip a leading numbering like "1 ", "2.3 ", "a. ", "iv. " so
    # "3 Related Work" and "3.1 Related Work" both match cleanly.
    n = re.sub(r"^(?:\d+(?:\.\d+)*|[a-z]+(?:\.[a-z]+)*)[\.\)]?\s+", "", n)
    n = n.strip()
    for tag in _PRIMARY_SECTION_NAMES:
        if n == tag or n.startswith(tag + " "):
            return "primary"
    for tag in _RELATED_SECTION_NAMES:
        if n == tag or n.startswith(tag + " "):
            return "related"
    return "other"


def _split_primary_and_related(sections) -> tuple[str, str]:
    """Return (primary_text, related_text) joined from a list of sections.

    Each section's classification is done by name. Anything we cannot
    classify falls into ``primary`` as a conservative default — we
    would rather over-include than throw away a real model description.
    """
    primary_parts: List[str] = []
    related_parts: List[str] = []
    for s in sections or []:
        kind = _classify_section_name(getattr(s, "name", "") or "")
        text = (getattr(s, "text", "") or "").strip()
        if not text:
            continue
        if kind == "related":
            related_parts.append(text)
        else:
            primary_parts.append(text)
    return "\n".join(primary_parts), "\n".join(related_parts)


# Patterns that, when present in the title, *unambiguously* identify
# the paper as a CNN-based text classifier. These are the canonical
# Kim 2014 ("Convolutional Neural Networks for Sentence
# Classification") variants — keeping the list tight avoids
# mislabelling generic CV CNN papers.
_TEXTCNN_TITLE_PATTERNS: tuple[str, ...] = (
    "convolutional neural networks for sentence classification",
    "convolutional neural network for sentence classification",
    "cnn for sentence classification",
    "convolutional neural networks for text classification",
    "cnn for text classification",
    "convolutional neural networks for sentence",
)

# Abstract / method patterns that strongly suggest TextCNN-style
# architecture. We require two or more of these to co-occur.
_TEXTCNN_METHOD_SIGNALS: tuple[str, ...] = (
    "convolutional neural network",
    "convolutional neural networks",
    "max-over-time pooling",
    "max over time pooling",
    "multiple filter widths",
    "filter widths",
    "static and non-static",
    "non-static channel",
    "word vectors",
    "one layer of convolution",
    "sentence classification",
)

# BERT requires at least one of these "we use BERT" patterns. A bare
# string match of "bert" in the references is NOT enough to claim the
# paper is a BERT paper.
_BERT_ACTIVE_PATTERNS: tuple[str, ...] = (
    "we use bert",
    "our bert model",
    "our bert",
    "bert-based",
    "bert based",
    "bert: pre-training",
    "pre-training of deep bidirectional",
    "we propose bert",
    "we introduce bert",
    "we present bert",
)

_BERT_TITLE_PATTERNS: tuple[str, ...] = (
    "bert: pre-training",
    "pre-training of deep bidirectional",
)

# Transformer patterns. Title / abstract hint preferred.
_TRANSFORMER_TITLE_PATTERNS: tuple[str, ...] = (
    "attention is all you need",
    "transformer",
)

_TRANSFORMER_METHOD_SIGNALS: tuple[str, ...] = (
    "self-attention",
    "self attention",
    "multi-head attention",
    "multi head attention",
    "scaled dot-product",
    "scaled dot product",
    "encoder-decoder",
    "encoder decoder",
    "seq2seq",
    "sequence-to-sequence",
    "sequence to sequence",
)


def _detect_model_name(
    title: str = "",
    text_lower: str = "",
    abstract: str | None = None,
    sections=None,
) -> str:
    """Best-effort ``model_name`` detection with primary-text priority.

    The priority order is:

    1. **Title patterns** — if the title matches a known unambiguous
       pattern (``"Convolutional Neural Networks for Sentence
       Classification"`` → TextCNN; ``"Attention Is All You Need"`` →
       Transformer; ``"BERT: Pre-training of …"`` → BERT), that wins.
    2. **Primary text** — title + abstract + method/architecture/
       experiments sections. This is where the paper describes its
       own model.
    3. **Related-work / references text** is consulted only as a
       last-resort fallback, so a paper that *cites* BERT does not
       get re-labelled as a BERT paper.

    The function is intentionally permissive on the fallback
    (anything that contains ``"transformer"`` → Transformer, etc.)
    so the existing offline smoke tests keep working.
    """
    title_low = (title or "").lower().strip()
    primary_text = (text_lower or "").strip()
    related_text = ""
    if abstract:
        primary_text = (primary_text + "\n" + abstract.lower()).strip()
    if sections:
        pri, rel = _split_primary_and_related(sections)
        if pri:
            primary_text = (primary_text + "\n" + pri.lower()).strip()
        related_text = rel.lower()
    # If the caller did not split text into primary / related, we
    # also keep ``text_lower`` as a weak fallback for the related
    # scan so behaviour stays reasonable.
    weak_text = related_text or (text_lower or "")

    # ------------------------------------------------------------------
    # 1. Title patterns
    # ------------------------------------------------------------------
    for pat in _TEXTCNN_TITLE_PATTERNS:
        if pat in title_low:
            return "TextCNN"
    for pat in _BERT_TITLE_PATTERNS:
        if pat in title_low:
            return "BERT"
    for pat in _TRANSFORMER_TITLE_PATTERNS:
        if pat in title_low:
            return "Transformer"

    # ------------------------------------------------------------------
    # 2. Primary text
    # ------------------------------------------------------------------
    # 2a. TextCNN: need title-level signal OR >=2 method signals in
    #     primary text. The "sentence classification" co-occurrence
    #     matters more than a bare "convolutional" mention.
    if primary_text:
        textcnn_method_hits = sum(
            1 for sig in _TEXTCNN_METHOD_SIGNALS if sig in primary_text
        )
        if textcnn_method_hits >= 2 and (
            "sentence classification" in primary_text
            or "text classification" in primary_text
            or "max-over-time pooling" in primary_text
            or "max over time pooling" in primary_text
        ):
            return "TextCNN"
        # 2b. BiLSTM / LSTM in primary text.
        if "bilstm" in primary_text or "bi-lstm" in primary_text:
            return "BiLSTM"
        if "lstm" in primary_text:
            return "LSTM"
        # 2c. BERT: title / abstract / method "active" patterns only.
        if any(pat in primary_text for pat in _BERT_ACTIVE_PATTERNS):
            return "BERT"
        if abstract and "bert" in abstract.lower():
            return "BERT"
        # 2d. Transformer: prefer method signals; fall back to bare
        #     "transformer" only when the method is non-MT.
        tx_hits = sum(1 for sig in _TRANSFORMER_METHOD_SIGNALS if sig in primary_text)
        if tx_hits >= 2:
            return "Transformer"
        if "transformer" in primary_text and tx_hits >= 1:
            return "Transformer"
        if "transformer" in primary_text and not (
            "bert" in primary_text or "bilstm" in primary_text
        ):
            return "Transformer"

    # ------------------------------------------------------------------
    # 3. Weak fallback (related-work / full text)
    # ------------------------------------------------------------------
    if weak_text:
        if "textcnn" in weak_text or "text cnn" in weak_text:
            return "TextCNN"
        if "bilstm" in weak_text or "bi-lstm" in weak_text:
            return "BiLSTM"
        if "bert" in weak_text:
            return "BERT"
        if "transformer" in weak_text:
            return "Transformer"
        if "lstm" in weak_text:
            return "LSTM"

    return (title or "UnknownModel")[:40].strip() or "UnknownModel"


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BasePaperExtractor(ABC):
    """Contract for any extractor that turns text into a ``PaperInfo``."""

    name: str = "base"

    @abstractmethod
    def extract(self, text: str) -> PaperInfo:
        ...

    def extract_from_document(self, document: PaperDocument) -> PaperInfo:
        """Default: fall back to extracting from the raw text.

        Subclasses (e.g. ``MockPaperExtractor``) override this to use
        the section / hyperparameter information from the document.
        """
        return self.extract(document.raw_text or "")


# ---------------------------------------------------------------------------
# Section-aware entry point
# ---------------------------------------------------------------------------


def _pick_hp(
    candidates: List[HyperparameterCandidate],
    name: str,
) -> Optional[str]:
    """Return the highest-confidence value for a hyperparameter name."""
    best: Optional[HyperparameterCandidate] = None
    for c in candidates:
        if c.name != name:
            continue
        if best is None or c.confidence > best.confidence:
            best = c
    return best.value if best else None


def _coerce_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return int(float(value))
        except ValueError:
            return None


def _coerce_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Mock / rule-based extractor (default for the MVP)
# ---------------------------------------------------------------------------


class MockPaperExtractor(BasePaperExtractor):
    """Rule-based extractor. No API key required.

    Designed so the MVP works fully offline. Reasonable defaults are
    filled in for the reproduction-relevant fields.
    """

    name = "mock"

    def extract(self, text: str) -> PaperInfo:
        text = (text or "").strip()
        text_lower = text.lower()

        title = _extract_title(text)
        abstract = _extract_abstract(text)
        task_type = _detect_task_type(text_lower)
        domain = _detect_domain(text_lower) if task_type != "machine translation" else "nlp"
        model_name = _detect_model_name(title, text_lower)
        datasets = _find_datasets(text)
        metrics = _find_metrics(text)

        # Machine-translation branch: the text-classification MVP does
        # not generate a real seq2seq model.  We still pick a faithful
        # ``model_name`` and a descriptive ``architecture`` so the
        # scaffold is recognisable, but we mark the run as outside
        # scope via ``unsupported_or_unclear_parts``.
        if task_type == "machine translation":
            if model_name not in {"Transformer", "BERT", "LSTM", "BiLSTM", "TextCNN"}:
                # Default to Transformer — the canonical encoder-decoder
                # introduced in "Attention Is All You Need".
                if any(k in text_lower for k in _MT_MODEL_KEYWORDS):
                    model_name = "Transformer"
                else:
                    model_name = "Transformer"
            architecture = (
                "encoder-decoder Transformer with multi-head self-attention "
                "(simplified MVP scaffold, not a real seq2seq model)"
            )
            datasets = _detect_mt_dataset(text_lower) if not datasets else datasets
            metrics = _detect_mt_metrics(text_lower)
        elif model_name == "TextCNN":
            architecture = (
                "Embedding -> multiple parallel Conv1d filters "
                "(kernel sizes 3, 4, 5) -> max-pool -> dropout -> linear classifier"
            )
        elif model_name == "BiLSTM":
            architecture = "Embedding -> BiLSTM -> mean/max pool -> linear classifier"
        elif model_name == "BERT":
            architecture = "Pretrained BERT encoder -> [CLS] pooled -> linear classifier"
        elif model_name == "Transformer":
            architecture = "Token + positional embedding -> Transformer encoder -> linear classifier"
        else:
            architecture = "Generic PyTorch model (skeleton only)"

        # Unsupported / assumptions tracking
        assumptions = [
            "Toy in-memory dataset is used in place of the real benchmark.",
            "Hyperparameters (batch size, epochs, learning rate) are best-effort guesses.",
        ]
        unsupported: List[str] = []
        if domain == "nlp" and task_type not in ("text classification", "machine translation"):
            unsupported.append(
                f"Detected NLP task '{task_type}', but MVP only generates a text-classification skeleton."
            )
        if domain == "cv":
            unsupported.append(
                "Computer-vision paper: only a generic PyTorch skeleton is generated."
            )
        if task_type == "machine translation":
            unsupported.append(
                "Machine translation is outside the current text-classification scaffold MVP; "
                "generated code is a simplified Transformer scaffold, not a full sequence-to-sequence "
                "reproduction."
            )
            assumptions.append(
                "The generated Transformer scaffold focuses on runnable architecture structure and "
                "toy training, not original WMT/BLEU reproduction."
            )
        if model_name not in {"TextCNN", "BiLSTM", "LSTM", "Transformer", "BERT"}:
            unsupported.append(
                f"Model '{model_name}' is not one of the supported MVP architectures; "
                "generic skeleton is generated."
            )
        if not datasets:
            unsupported.append("No dataset names detected in the paper text.")

        # Contributions: take a few abstract sentences.
        contrib: List[str] = []
        for sent in re.split(r"(?<=[.!?])\s+", abstract):
            s = sent.strip()
            if 20 <= len(s) <= 200:
                contrib.append(s)
            if len(contrib) >= 3:
                break
        if not contrib:
            contrib = [abstract[:200].strip()] if abstract else []

        return PaperInfo(
            title=title,
            abstract=abstract,
            task_type=task_type,
            domain=domain,
            model_name=model_name,
            model_architecture=architecture,
            dataset=datasets or ["toy_dataset"],
            loss_function="cross_entropy",
            metrics=metrics,
            optimizer="adam",
            batch_size=32,
            epochs=2,
            learning_rate=1e-3,
            key_contributions=contrib,
            reproduction_assumptions=assumptions,
            unsupported_or_unclear_parts=unsupported,
        )

    def extract_from_document(self, document: PaperDocument) -> PaperInfo:
        """Section-aware variant: uses document.title/abstract/sections/hyperparameters.

        The model detection here is *richer* than the plain-text path
        because we can route BERT / Transformer / LSTM mentions
        through the ``primary_text`` priority (title + abstract +
        method/architecture sections) and ignore the same words when
        they only appear in Related Work / References. See
        ``_detect_model_name``.
        """
        title = document.title or _extract_title(document.raw_text or "")
        abstract = document.abstract or _extract_abstract(document.raw_text or "")
        text_lower = (document.raw_text or "").lower()
        # Combine raw_text + abstract so the task_type / dataset / model
        # detectors see both — in real arXiv PDFs the abstract often
        # carries the only copy of WMT / BLEU / "convolutional neural
        # network for sentence classification" cues.
        combined = text_lower
        if abstract and abstract.lower() not in combined:
            combined = (combined + "\n" + abstract.lower()).strip()

        task_type = _detect_task_type(combined)
        domain = _detect_domain(combined) if task_type != "machine translation" else "nlp"
        model_name = _detect_model_name(
            title=title,
            text_lower=text_lower,
            abstract=abstract,
            sections=document.sections,
        )

        if task_type == "machine translation":
            if model_name not in {"Transformer", "BERT", "LSTM", "BiLSTM", "TextCNN"}:
                model_name = "Transformer"
            architecture = (
                "encoder-decoder Transformer with multi-head self-attention "
                "(simplified MVP scaffold, not a real seq2seq model)"
            )
        elif model_name == "TextCNN":
            architecture = (
                "Embedding -> multiple parallel Conv1d filters "
                "(kernel sizes 3, 4, 5) -> max-pool -> dropout -> linear classifier"
            )
        elif model_name == "BiLSTM":
            architecture = "Embedding -> BiLSTM -> mean/max pool -> linear classifier"
        elif model_name == "BERT":
            architecture = "Pretrained BERT encoder -> [CLS] pooled -> linear classifier"
        elif model_name == "Transformer":
            architecture = "Token + positional embedding -> Transformer encoder -> linear classifier"
        else:
            architecture = "Generic PyTorch model (skeleton only)"

        datasets = _find_datasets(combined)
        if not datasets:
            datasets = _find_datasets(document.raw_text or "")
        if task_type == "machine translation":
            mt_datasets = _detect_mt_dataset(combined)
            # Prefer WMT-style names over the generic "toy_dataset" placeholder.
            if not datasets or datasets == ["toy_dataset"]:
                datasets = mt_datasets
            metrics = _detect_mt_metrics(combined)
        else:
            metrics = _find_metrics(combined)

        # Hyperparameters from the document's candidates win over defaults.
        hp = document.candidate_hyperparameters
        opt = _pick_hp(hp, "optimizer")
        bs = _coerce_int(_pick_hp(hp, "batch_size"))
        ep = _coerce_int(_pick_hp(hp, "epochs"))
        lr = _coerce_float(_pick_hp(hp, "learning_rate"))

        assumptions = [
            "Toy in-memory dataset is used in place of the real benchmark.",
        ]
        if bs is None or ep is None or lr is None:
            assumptions.append(
                "Some hyperparameters were not detected in the paper; using best-effort defaults."
            )
        # If the document had no sections at all, flag that we fell back to raw text.
        if not document.sections:
            assumptions.append(
                "Section-aware parser could not detect section headings; "
                "extraction ran on raw_text only."
            )

        unsupported: List[str] = list(document.warnings)
        if model_name not in {"TextCNN", "BiLSTM", "LSTM", "Transformer", "BERT"}:
            unsupported.append(
                f"Model '{model_name}' is not one of the supported MVP architectures; "
                "generic skeleton is generated."
            )
        if task_type == "machine translation":
            unsupported.append(
                "Machine translation is outside the current text-classification scaffold MVP; "
                "generated code is a simplified Transformer scaffold, not a full sequence-to-sequence "
                "reproduction."
            )
            assumptions.append(
                "The generated Transformer scaffold focuses on runnable architecture structure and "
                "toy training, not original WMT/BLEU reproduction."
            )

        contrib: List[str] = []
        if abstract:
            for sent in re.split(r"(?<=[.!?])\s+", abstract):
                s = sent.strip()
                if 20 <= len(s) <= 200:
                    contrib.append(s)
                if len(contrib) >= 3:
                    break
        if not contrib and abstract:
            contrib = [abstract[:200].strip()]

        return PaperInfo(
            title=title,
            abstract=abstract,
            task_type=task_type,
            domain=domain,
            model_name=model_name,
            model_architecture=architecture,
            dataset=datasets or ["toy_dataset"],
            loss_function="cross_entropy",
            metrics=metrics or ["accuracy"],
            optimizer=(opt or "adam").lower(),
            batch_size=bs if bs is not None else 32,
            epochs=ep if ep is not None else 2,
            learning_rate=lr if lr is not None else 1e-3,
            key_contributions=contrib,
            reproduction_assumptions=assumptions,
            unsupported_or_unclear_parts=unsupported,
        )


# ---------------------------------------------------------------------------
# Claude / LLM extractor (skeleton)
# ---------------------------------------------------------------------------


class ClaudePaperExtractor(BasePaperExtractor):
    """Skeleton for a real LLM-backed extractor.

    It is not used in the MVP. The intent is to show where to plug in a
    real call: read ``ANTHROPIC_API_KEY`` from env, send the paper text
    (truncated), and parse the response as JSON into ``PaperInfo``.
    """

    name = "claude"

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-6"):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model

    def extract(self, text: str) -> PaperInfo:
        if not self.api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Falling back to MockPaperExtractor "
                "is recommended for the MVP."
            )
        # NOTE: real implementation would call the Anthropic API here and
        # parse the response into PaperInfo. Kept as a stub so the MVP
        # stays offline-first.
        raise NotImplementedError(
            "ClaudePaperExtractor is a skeleton. Use MockPaperExtractor for the MVP."
        )

    def extract_from_document(self, document: PaperDocument) -> PaperInfo:
        """Build a high-quality prompt from a PaperDocument and return PaperInfo.

        Falls back to the abstract (or raw text) on extraction failure
        so callers always get a non-empty result when the document has
        any text.
        """
        prompt = build_prompt_from_document(document)
        try:
            return self.extract(prompt)
        except (NotImplementedError, RuntimeError):
            # No API key / not implemented: degrade gracefully to the
            # mock-style extraction using the document's text only.
            text = document.abstract or document.raw_text or ""
            from .paper_extractor import MockPaperExtractor

            return MockPaperExtractor().extract(text)

    def build_prompt(self, document: PaperDocument) -> str:
        """Expose the prompt for inspection / debugging."""
        return build_prompt_from_document(document)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def get_extractor(name: Optional[str] = None) -> BasePaperExtractor:
    """Factory: return a configured extractor by name.

    Default is ``"mock"``. Set ``PAPER2CODE_EXTRACTOR=claude`` to use the
    (skeleton) Claude extractor.
    """
    name = (name or os.environ.get("PAPER2CODE_EXTRACTOR") or "mock").lower()
    if name == "mock":
        return MockPaperExtractor()
    if name == "claude":
        return ClaudePaperExtractor()
    raise ValueError(f"Unknown extractor: {name!r}")


def extract_paper_info(text: str, extractor: Optional[BasePaperExtractor] = None) -> PaperInfo:
    """Convenience wrapper that defaults to the mock extractor."""
    ext = extractor or get_extractor()
    return ext.extract(text)


def extract_paper_info_from_document(
    document: PaperDocument,
    extractor: Optional[BasePaperExtractor] = None,
) -> PaperInfo:
    """Section-aware convenience wrapper. Falls back to the configured extractor."""
    ext = extractor or get_extractor()
    return ext.extract_from_document(document)


# ---------------------------------------------------------------------------
# LLM prompt builder (used by ClaudePaperExtractor.extract_from_document)
# ---------------------------------------------------------------------------


def build_prompt_from_document(document: PaperDocument) -> str:
    """Build a Claude-friendly prompt from a :class:`PaperDocument`.

    The prompt is plain text, fits within roughly 12k characters, and
    gives the model the structured fields it needs without dumping the
    entire raw text.
    """
    parts: list[str] = []
    parts.append(
        "You are a structured information extractor. Read the paper and "
        "return a JSON object matching this schema:\n"
        f"{json.dumps({'title': str, 'task_type': str, 'domain': str, 'model_name': str, 'model_architecture': str, 'dataset': list, 'loss_function': str, 'metrics': list, 'optimizer': str, 'batch_size': int, 'epochs': int, 'learning_rate': float})}\n"
        "Respond with JSON only. No commentary.\n"
    )
    if document.title:
        parts.append(f"Title: {document.title}\n")
    if document.abstract:
        parts.append(f"Abstract: {truncate(document.abstract, 1500)}\n")
    if document.sections:
        parts.append("Key sections:\n")
        for s in document.sections[:8]:
            parts.append(f"--- {s.name} (page {s.start_page}) ---\n")
            parts.append(truncate(s.text, 1200) + "\n")
    if document.tables:
        parts.append("Tables:\n")
        for t in document.tables[:5]:
            parts.append(f"[page {t.page}]\n{t.markdown}\n\n")
    if document.candidate_hyperparameters:
        parts.append("Candidate hyperparameters (from heuristics):\n")
        for h in document.candidate_hyperparameters[:20]:
            parts.append(f"- {h.name} = {h.value} (confidence {h.confidence:.2f})\n")
        parts.append("\n")
    if document.warnings:
        parts.append("Parser warnings:\n")
        for w in document.warnings:
            parts.append(f"- {w}\n")
    return "".join(parts)[:12000]
