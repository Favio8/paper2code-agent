"""Registry mapping paper-level dataset names to HuggingFace datasets.

The Paper2Code MVP only knows about a small set of common NLP text
classification benchmarks. When ``PaperInfo.dataset`` contains one of
the recognised names, :func:`match_dataset_spec` returns the matching
:class:`DatasetSpec` so the code generator can wire it up in
``src/dataset_registry.py`` and ``configs/default.yaml``.

Hard rules
----------

* The main project **never** downloads real datasets. This registry is
  only metadata; loading is opt-in via the generated project's config.
* Adding a new dataset is additive: define a :class:`DatasetSpec`,
  append it to :data:`_SPECS`. No other module needs to change.
* Specs must round-trip through ``to_dict`` / :func:`match_dataset_spec`
  for the generated project to consume them.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    """How to load a single HuggingFace dataset.

    Attributes
    ----------
    canonical_name:
        Human-friendly identifier (e.g. ``"SST-2"``).
    aliases:
        Lowercase strings that :func:`match_dataset_spec` will check
        against. Each alias should be unique across all specs.
    hf_path:
        The first argument to :func:`datasets.load_dataset`. For GLUE
        subtasks this is ``"glue"`` and the subtask goes in
        ``hf_name``.
    hf_name:
        Optional second argument to :func:`datasets.load_dataset`.
    text_field:
        Column in the dataset rows to feed into the model. For pair
        datasets (e.g. MRPC) we only feed the first sentence in this
        MVP and record the limitation in ``notes``.
    label_field:
        Column carrying the integer label.
    train_split, validation_split, test_split:
        Standard split names. ``None`` means the split does not exist.
    task_type:
        Always ``"text_classification"`` for now; reserved for future
        task types.
    num_classes:
        Number of distinct labels. ``None`` if it has to be inferred
        at runtime.
    notes:
        Free-form limitations / caveats shown in the report.
    """

    canonical_name: str
    aliases: List[str] = field(default_factory=list)
    hf_path: str = ""
    hf_name: Optional[str] = None
    text_field: str = "text"
    label_field: str = "label"
    train_split: str = "train"
    validation_split: Optional[str] = None
    test_split: Optional[str] = None
    task_type: str = "text_classification"
    num_classes: Optional[int] = None
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Spec catalogue
# ---------------------------------------------------------------------------


_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        canonical_name="SST-2",
        aliases=["sst-2", "sst2", "stanford sentiment treebank"],
        hf_path="glue",
        hf_name="sst2",
        text_field="sentence",
        label_field="label",
        train_split="train",
        validation_split="validation",
        num_classes=2,
        notes="Single-sentence binary sentiment. Standard GLUE split.",
    ),
    DatasetSpec(
        canonical_name="MRPC",
        aliases=["mrpc", "microsoft research paraphrase corpus"],
        hf_path="glue",
        hf_name="mrpc",
        text_field="sentence1",
        label_field="label",
        train_split="train",
        validation_split="validation",
        num_classes=2,
        notes=(
            "Pair-input dataset. This adapter feeds only sentence1 in "
            "the MVP; sentence2 is ignored until a pair encoder is wired up."
        ),
    ),
    DatasetSpec(
        canonical_name="AG News",
        aliases=["ag news", "ag_news", "agnews"],
        hf_path="ag_news",
        hf_name=None,
        text_field="text",
        label_field="label",
        train_split="train",
        validation_split="test",
        num_classes=4,
        notes="4-class news topic classification. GLUE-style binary metric.",
    ),
    DatasetSpec(
        canonical_name="IMDB",
        aliases=["imdb", "imdb movie reviews"],
        hf_path="imdb",
        hf_name=None,
        text_field="text",
        label_field="label",
        train_split="train",
        validation_split="test",
        num_classes=2,
        notes="Binary sentiment. Long reviews truncated by max_len.",
    ),
    DatasetSpec(
        canonical_name="TREC",
        aliases=["trec", "trec question classification"],
        hf_path="trec",
        hf_name=None,
        text_field="text",
        label_field="coarse_label",
        train_split="train",
        validation_split="test",
        num_classes=6,
        notes=(
            "Question classification. Uses 'coarse_label' (6 classes); "
            "fine_label is ignored in this MVP."
        ),
    ),
    DatasetSpec(
        canonical_name="Yelp Polarity",
        aliases=["yelp polarity", "yelp_polarity"],
        hf_path="yelp_polarity",
        hf_name=None,
        text_field="text",
        label_field="label",
        train_split="train",
        validation_split="test",
        num_classes=2,
        notes="Binary Yelp review polarity.",
    ),
    DatasetSpec(
        canonical_name="DBpedia 14",
        aliases=["dbpedia", "dbpedia 14", "dbpedia_14"],
        hf_path="dbpedia_14",
        hf_name=None,
        text_field="content",
        label_field="label",
        train_split="train",
        validation_split="test",
        num_classes=14,
        notes="14-class ontology classification over DBpedia abstracts.",
    ),
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


_PUNCT_RE = re.compile(r"[\s_\-]+")
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_dataset_name(name: str) -> str:
    """Return a normalised lower-case form of a dataset name.

    The normalisation is intentionally simple: lower-case, collapse
    spaces / underscores / hyphens to single spaces, strip all other
    non-alphanumeric characters. ``"SST-2"`` -> ``"sst 2"``,
    ``"AG_News"`` -> ``"ag news"``.
    """
    if name is None:
        return ""
    s = str(name).strip().lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _NONALNUM_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _alias_key(s: str) -> str:
    """Aggressive normalisation for alias comparison.

    Lower-cases, strips every non-alphanumeric character including
    hyphens, underscores, and spaces. So ``"SST-2"``, ``"sst2"``,
    ``"SST 2"`` and ``"sst_2"`` all collapse to ``"sst2"``.
    """
    if not s:
        return ""
    s = s.lower()
    return _NONALNUM_RE.sub("", s)


def match_dataset_spec(dataset_names: List[str]) -> Optional[DatasetSpec]:
    """Return the first matching :class:`DatasetSpec` for ``dataset_names``.

    The match is alias-based: a name is normalised aggressively (any
    non-alphanumeric character is treated as a separator) and compared
    against every spec's ``aliases``. Returns ``None`` if nothing
    matches.
    """
    if not dataset_names:
        return None
    for raw in dataset_names:
        key = _alias_key(raw)
        if not key:
            continue
        for spec in _SPECS:
            for alias in spec.aliases:
                if _alias_key(alias) == key:
                    return spec
    return None


def get_supported_dataset_specs() -> List[DatasetSpec]:
    """Return a fresh list of every registered :class:`DatasetSpec`."""
    return list(_SPECS)


def get_dataset_spec_by_canonical_name(canonical_name: str) -> Optional[DatasetSpec]:
    """Look up a spec by its :attr:`DatasetSpec.canonical_name`."""
    for spec in _SPECS:
        if spec.canonical_name == canonical_name:
            return spec
    return None
