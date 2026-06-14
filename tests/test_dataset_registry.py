"""Tests for the dataset registry in ``app.dataset_registry``.

No network. The registry is pure metadata so we only test the
in-memory :class:`DatasetSpec` catalogue and the matching helpers.
"""

from __future__ import annotations

import pytest

from app.dataset_registry import (
    DatasetSpec,
    get_dataset_spec_by_canonical_name,
    get_supported_dataset_specs,
    match_dataset_spec,
    normalize_dataset_name,
)


# ---------------------------------------------------------------------------
# normalize_dataset_name
# ---------------------------------------------------------------------------


def test_normalize_lowercases_and_strips():
    assert normalize_dataset_name("SST-2") == "sst 2"


def test_normalize_collapses_underscores_and_hyphens():
    assert normalize_dataset_name("AG_News") == "ag news"
    assert normalize_dataset_name("dbpedia_14") == "dbpedia 14"


def test_normalize_strips_punctuation():
    assert normalize_dataset_name("Yelp! Polarity?!") == "yelp polarity"


def test_normalize_empty_inputs():
    assert normalize_dataset_name("") == ""
    assert normalize_dataset_name(None) == ""


# ---------------------------------------------------------------------------
# match_dataset_spec
# ---------------------------------------------------------------------------


def test_match_sst2_exact_canonical():
    spec = match_dataset_spec(["SST-2"])
    assert spec is not None
    assert spec.canonical_name == "SST-2"
    assert spec.hf_path == "glue"
    assert spec.hf_name == "sst2"
    assert spec.text_field == "sentence"
    assert spec.label_field == "label"
    assert spec.num_classes == 2


def test_match_sst2_lowercase_alias():
    spec = match_dataset_spec(["sst2"])
    assert spec is not None
    assert spec.canonical_name == "SST-2"


def test_match_ag_news():
    spec = match_dataset_spec(["AG News"])
    assert spec is not None
    assert spec.canonical_name == "AG News"
    assert spec.hf_path == "ag_news"
    assert spec.hf_name is None
    assert spec.num_classes == 4


def test_match_imdb():
    spec = match_dataset_spec(["IMDB"])
    assert spec is not None
    assert spec.canonical_name == "IMDB"
    assert spec.text_field == "text"


def test_match_mrpc():
    spec = match_dataset_spec(["MRPC"])
    assert spec is not None
    assert spec.canonical_name == "MRPC"
    assert "sentence1" in (spec.notes or "") or "pair" in (spec.notes or "").lower()


def test_match_trec():
    spec = match_dataset_spec(["TREC"])
    assert spec is not None
    assert spec.canonical_name == "TREC"
    assert spec.num_classes == 6


def test_match_yelp_polarity():
    spec = match_dataset_spec(["Yelp Polarity"])
    assert spec is not None
    assert spec.canonical_name == "Yelp Polarity"


def test_match_dbpedia_14():
    spec = match_dataset_spec(["DBpedia 14"])
    assert spec is not None
    assert spec.canonical_name == "DBpedia 14"
    assert spec.num_classes == 14


def test_match_unknown_dataset_returns_none():
    spec = match_dataset_spec(["SomeRandomBenchmark"])
    assert spec is None


def test_match_empty_input_returns_none():
    assert match_dataset_spec([]) is None
    assert match_dataset_spec(None) is None  # type: ignore[arg-type]


def test_match_tries_every_name():
    """If the first name doesn't match, we keep looking through the list."""
    spec = match_dataset_spec(["SomeUnknown", "AG News", "OtherUnknown"])
    assert spec is not None
    assert spec.canonical_name == "AG News"


# ---------------------------------------------------------------------------
# get_supported_dataset_specs
# ---------------------------------------------------------------------------


def test_supported_specs_non_empty():
    specs = get_supported_dataset_specs()
    assert specs
    assert len(specs) >= 7


def test_supported_specs_have_required_fields():
    for spec in get_supported_dataset_specs():
        assert isinstance(spec, DatasetSpec)
        assert spec.canonical_name
        assert spec.hf_path
        assert spec.text_field
        assert spec.label_field
        assert spec.aliases, f"{spec.canonical_name} has no aliases"
        assert spec.train_split, f"{spec.canonical_name} has no train_split"


def test_supported_specs_aliases_are_unique():
    seen: dict[str, str] = {}
    for spec in get_supported_dataset_specs():
        for alias in spec.aliases:
            assert alias not in seen, f"alias {alias!r} duplicated between {seen[alias]} and {spec.canonical_name}"
            seen[alias] = spec.canonical_name


def test_get_dataset_spec_by_canonical_name():
    spec = get_dataset_spec_by_canonical_name("SST-2")
    assert spec is not None
    assert spec.canonical_name == "SST-2"


def test_get_dataset_spec_by_canonical_name_unknown():
    assert get_dataset_spec_by_canonical_name("NotInRegistry") is None


# ---------------------------------------------------------------------------
# DatasetSpec.to_dict
# ---------------------------------------------------------------------------


def test_dataset_spec_round_trip_to_dict():
    spec = match_dataset_spec(["SST-2"])
    assert spec is not None
    d = spec.to_dict()
    assert d["canonical_name"] == "SST-2"
    assert d["hf_path"] == "glue"
    assert d["hf_name"] == "sst2"
    assert d["text_field"] == "sentence"
    assert d["label_field"] == "label"
    assert d["train_split"] == "train"
    assert d["validation_split"] == "validation"
    assert d["num_classes"] == 2
    assert isinstance(d["aliases"], list)


@pytest.mark.parametrize(
    "name,canonical",
    [
        ("SST-2", "SST-2"),
        ("sst2", "SST-2"),
        ("AG News", "AG News"),
        ("agnews", "AG News"),
        ("IMDB", "IMDB"),
        ("TREC", "TREC"),
        ("Yelp Polarity", "Yelp Polarity"),
        ("DBpedia 14", "DBpedia 14"),
    ],
)
def test_match_known_datasets(name, canonical):
    spec = match_dataset_spec([name])
    assert spec is not None
    assert spec.canonical_name == canonical
