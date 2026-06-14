"""Tests for the generated project's dataset modes.

We never reach the network. The tests:

1. Drive the **toy** path end-to-end (real dataloader, real tensors).
2. Drive the **huggingface** path *without* installing the
   ``datasets`` library. We monkeypatch ``src.dataset._try_import_datasets``
   (and ``sys.modules``) to simulate "not installed" → expect a clear
   ``ImportError`` with our actionable message.
3. Simulate a misconfigured run: ``text_field`` / ``label_field``
   missing from the dataset rows. We monkeypatch
   ``_try_import_datasets`` to return a stub ``datasets`` module that
   returns a fake in-memory dataset.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import List, Tuple

import pytest

from app.code_generator import generate_pytorch_project
from app.schemas import PaperInfo


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_paper() -> PaperInfo:
    return PaperInfo(
        title="Reproduction with a real benchmark",
        abstract="A model trained on SST-2.",
        task_type="text classification",
        domain="nlp",
        model_name="TextCNN",
        model_architecture="Embedding -> Conv1d -> max-pool -> linear",
        dataset=["SST-2"],
        metrics=["accuracy"],
        batch_size=4,
        epochs=1,
        learning_rate=1e-3,
    )


def _import_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {module_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def generated_dataset_module(tmp_path: Path):
    """Generate a project and import its ``src.dataset`` module."""
    project = generate_pytorch_project(_make_paper(), output_root=str(tmp_path))
    root = Path(project.output_dir)
    sys.path.insert(0, str(root))
    try:
        mod = _import_from_path("gen_dataset_for_modes", root / "src" / "dataset.py")
        yield mod, root
    finally:
        sys.path.remove(str(root))
        sys.modules.pop("gen_dataset_for_modes", None)


# ---------------------------------------------------------------------------
# Toy mode
# ---------------------------------------------------------------------------


def test_toy_mode_creates_dataloader(generated_dataset_module):
    mod, _root = generated_dataset_module
    train_loader, val_loader = mod.create_dataloaders({})
    assert train_loader is not None
    assert val_loader is None
    x, y = next(iter(train_loader))
    assert str(x.dtype) == "torch.int64"
    assert x.ndim == 2  # [B, L]
    assert len(y) == x.shape[0]


def test_toy_mode_ignores_hf_keys(generated_dataset_module):
    """Even if the config accidentally has hf_* keys, source=toy wins."""
    mod, _root = generated_dataset_module
    cfg = {
        "training": {"batch_size": 4},
        "dataset": {
            "source": "toy",
            "use_huggingface": False,
            "hf_path": "glue",  # would error if HF path triggered
        },
    }
    train_loader, _ = mod.create_dataloaders(cfg)
    assert train_loader is not None


# ---------------------------------------------------------------------------
# HuggingFace mode — datasets not installed
# ---------------------------------------------------------------------------


def test_huggingface_mode_without_datasets_raises_clear_error(
    generated_dataset_module, monkeypatch
):
    """When ``source='huggingface'`` and ``datasets`` is not installed,
    we expect an ``ImportError`` with our actionable install message.

    Strategy: drop any cached ``datasets`` import from ``sys.modules``
    *and* make ``import datasets`` fail with ``ImportError`` (without
    touching the real install).
    """
    mod, _root = generated_dataset_module

    # Block any real import of ``datasets``: pretend the module does
    # not exist on sys.path.
    monkeypatch.setitem(sys.modules, "datasets", None)

    cfg = {
        "training": {"batch_size": 4},
        "dataset": {
            "source": "huggingface",
            "use_huggingface": True,
            "hf_path": "glue",
            "hf_name": "sst2",
            "text_field": "sentence",
            "label_field": "label",
            "train_split": "train",
            "validation_split": "validation",
        },
    }
    with pytest.raises(ImportError) as exc_info:
        mod.create_dataloaders(cfg)
    msg = str(exc_info.value)
    assert "datasets" in msg
    assert "pip install datasets" in msg


# ---------------------------------------------------------------------------
# HuggingFace mode — datasets "installed" but field missing
# ---------------------------------------------------------------------------


class _FakeRows:
    """Minimal stand-in for a HF ``Dataset`` split."""

    def __init__(self, rows: List[dict]):
        self._rows = list(rows)
        self.column_names = list(rows[0].keys()) if rows else []

    def __len__(self):
        return len(self._rows)

    def select(self, idxs):
        return _FakeRows([self._rows[i] for i in idxs])

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, idx):
        return self._rows[idx]


def _make_fake_datasets_module(
    splits: dict,
) -> types.ModuleType:
    """Build a fake ``datasets`` module exposing only ``load_dataset``."""

    def load_dataset(path, name=None, cache_dir=None, **kwargs):
        # Return a dict-like {split: _FakeRows}.
        return dict(splits)

    fake = types.ModuleType("datasets")
    fake.load_dataset = load_dataset  # type: ignore[attr-defined]
    return fake


def _install_fake_datasets(monkeypatch, splits: dict) -> None:
    fake = _make_fake_datasets_module(splits)
    monkeypatch.setitem(sys.modules, "datasets", fake)


def test_huggingface_missing_text_field_raises(generated_dataset_module, monkeypatch):
    mod, _root = generated_dataset_module
    # The fake dataset only has columns "wrong_text" and "label" — the
    # text_field we ask for does not exist.
    splits = {
        "train": _FakeRows(
            [
                {"wrong_text": "good movie", "label": 0},
                {"wrong_text": "bad movie", "label": 1},
            ]
        ),
    }
    _install_fake_datasets(monkeypatch, splits)
    cfg = {
        "training": {"batch_size": 2},
        "dataset": {
            "source": "huggingface",
            "use_huggingface": True,
            "hf_path": "fake",
            "hf_name": None,
            "text_field": "sentence",  # NOT in fake dataset
            "label_field": "label",
            "train_split": "train",
            "validation_split": None,
        },
    }
    with pytest.raises(KeyError) as exc_info:
        mod.create_dataloaders(cfg)
    assert "text_field" in str(exc_info.value)
    assert "sentence" in str(exc_info.value)


def test_huggingface_missing_label_field_raises(generated_dataset_module, monkeypatch):
    mod, _root = generated_dataset_module
    splits = {
        "train": _FakeRows(
            [
                {"text": "good movie", "wrong_label": 0},
            ]
        ),
    }
    _install_fake_datasets(monkeypatch, splits)
    cfg = {
        "training": {"batch_size": 2},
        "dataset": {
            "source": "huggingface",
            "use_huggingface": True,
            "hf_path": "fake",
            "hf_name": None,
            "text_field": "text",
            "label_field": "label",  # NOT in fake dataset
            "train_split": "train",
            "validation_split": None,
        },
    }
    with pytest.raises(KeyError) as exc_info:
        mod.create_dataloaders(cfg)
    assert "label_field" in str(exc_info.value)
    assert "label" in str(exc_info.value)


def test_huggingface_happy_path_with_fake_datasets(generated_dataset_module, monkeypatch):
    """End-to-end through the HF path, with a fake ``datasets`` lib.

    No network. We just verify the adapter yields a real DataLoader
    whose batches have the right shape.
    """
    mod, _root = generated_dataset_module
    rows = [
        {"text": "good movie", "label": 0},
        {"text": "bad movie", "label": 1},
        {"text": "ok movie", "label": 0},
        {"text": "worst movie", "label": 1},
    ]
    splits = {
        "train": _FakeRows(rows),
        "validation": _FakeRows(rows[:2]),
    }
    _install_fake_datasets(monkeypatch, splits)
    cfg = {
        "training": {"batch_size": 2},
        "dataset": {
            "source": "huggingface",
            "use_huggingface": True,
            "hf_path": "fake",
            "hf_name": None,
            "text_field": "text",
            "label_field": "label",
            "train_split": "train",
            "validation_split": "validation",
            "max_samples": 0,
        },
    }
    train_loader, val_loader = mod.create_dataloaders(cfg)
    x, y = next(iter(train_loader))
    assert x.shape[0] == 2
    # The loader shuffles the training data, so the labels can be any
    # combination. We only assert that they are valid 0/1 integers in
    # the right length and type.
    assert len(y) == 2
    assert set(int(v) for v in y.tolist()) <= {0, 1}
    assert val_loader is not None
    vx, vy = next(iter(val_loader))
    assert vx.shape[0] == 2


def test_use_huggingface_flag_alone_is_enough(generated_dataset_module, monkeypatch):
    """``source`` left at the default value but ``use_huggingface=true``
    should still activate the HF path."""
    mod, _root = generated_dataset_module
    splits = {
        "train": _FakeRows(
            [
                {"text": "good", "label": 0},
                {"text": "bad", "label": 1},
            ]
        ),
    }
    _install_fake_datasets(monkeypatch, splits)
    cfg = {
        "training": {"batch_size": 2},
        "dataset": {
            "source": "toy",  # not "huggingface", but the boolean wins
            "use_huggingface": True,
            "hf_path": "fake",
            "hf_name": None,
            "text_field": "text",
            "label_field": "label",
            "train_split": "train",
            "validation_split": None,
        },
    }
    train_loader, _ = mod.create_dataloaders(cfg)
    assert train_loader is not None
