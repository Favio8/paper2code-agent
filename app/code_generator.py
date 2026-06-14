"""Generate a runnable PyTorch reproduction project from a ``PaperInfo``.

The generator writes a self-contained directory under ``generated_projects/``
with a TextCNN-style text classification skeleton, a toy in-memory
dataset by default, training / evaluation scripts, a YAML config, a
README and a pytest smoke test. The exact architecture is chosen based
on ``paper_info.model_name`` when possible; otherwise it falls back to
the TextCNN skeleton, which is the safest default for an MVP.

Dataset modes
-------------

The generated project supports two data sources, selected via
``configs/default.yaml``:

* ``source: "toy"`` (default) — uses the built-in toy in-memory
  dataset. Always available, no network, smoke test stays fast.
* ``source: "huggingface"`` — uses the HuggingFace ``datasets`` library
  to fetch a real benchmark (e.g. ``glue/sst2``). Requires
  ``pip install datasets``; the project does **not** install it
  automatically. The download only happens when the user explicitly
  switches ``source`` to ``"huggingface"`` (or sets
  ``use_huggingface: true``).

A ``src/dataset_registry.py`` file is generated alongside the
skeleton, holding the matched :class:`DatasetSpec` for the paper's
datasets (or ``None`` if nothing was recognised).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import yaml

from .dataset_registry import DatasetSpec, match_dataset_spec
from .schemas import GeneratedProjectInfo, PaperInfo
from .utils import ensure_dir, list_files, safe_project_name


# ---------------------------------------------------------------------------
# Templated files
# ---------------------------------------------------------------------------


def _model_template(paper: PaperInfo) -> str:
    """Return Python source for the model.

    Always emits a TextCNN-compatible interface (``forward(x)`` with
    ``x`` of shape ``[B, L]``). The architecture itself is selected by
    ``paper.model_name`` but the public API stays the same so downstream
    training / tests do not need to branch.
    """
    name = paper.model_name or "TextCNN"
    if name == "BiLSTM":
        return _BILSTM_PY
    if name == "BERT":
        # BERT needs external weights; we still emit a forward-compatible
        # skeleton that uses a small embedding fallback so the smoke
        # test runs without internet.
        return _BERT_FALLBACK_PY
    if name == "Transformer":
        return _TRANSFORMER_PY
    return _TEXTCNN_PY


_TEXTCNN_PY = '''"""TextCNN text classification model.

Architecture: Embedding -> parallel Conv1d (kernel sizes 3,4,5) ->
max-pool over time -> dropout -> linear classifier.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        num_filters: int = 128,
        kernel_sizes=(3, 4, 5),
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embed_dim,
                    out_channels=num_filters,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L]
        emb = self.embedding(x)            # [B, L, E]
        emb = emb.transpose(1, 2)          # [B, E, L]
        outs = []
        for conv in self.convs:
            h = F.relu(conv(emb))          # [B, F, L']
            h = h.max(dim=-1).values       # [B, F]
            outs.append(h)
        feat = torch.cat(outs, dim=-1)     # [B, F * K]
        feat = self.dropout(feat)
        return self.classifier(feat)       # [B, num_classes]


Model = TextCNN
'''

_BILSTM_PY = '''"""BiLSTM text classification model (skeleton)."""

from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)                     # [B, L, E]
        out, _ = self.lstm(emb)                     # [B, L, 2H]
        pooled = out.mean(dim=1)                    # [B, 2H]
        return self.classifier(self.dropout(pooled))


Model = BiLSTMClassifier
'''

_TRANSFORMER_PY = '''"""Vanilla Transformer encoder text classifier (skeleton)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 256,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.pos_embed = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        positions = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        h = self.embed_tokens(x) + self.pos_embed(positions)
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.classifier(self.dropout(pooled))


Model = TransformerClassifier
'''

_BERT_FALLBACK_PY = '''"""BERT-style classifier skeleton.

This MVP variant does NOT depend on the ``transformers`` package or any
network downloads. It implements a small Transformer encoder so the
project runs offline. To use a real BERT checkpoint, replace this file
with a HuggingFace-based implementation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import _transformer as _t  # type: ignore


class BertLikeClassifier(_t.TransformerClassifier):
    def __init__(self, vocab_size: int, num_classes: int, **kwargs):
        kwargs.setdefault("embed_dim", 128)
        kwargs.setdefault("nhead", 4)
        kwargs.setdefault("num_layers", 2)
        super().__init__(vocab_size=vocab_size, num_classes=num_classes, **kwargs)


Model = BertLikeClassifier
'''


_DATASET_PY = '''"""Dataset adapters for the generated reproduction project.

Two data sources are supported, selected by the ``dataset`` block in
``configs/default.yaml``:

* ``source: "toy"`` (default) — uses :class:`ToyTextDataset`, a small
  in-memory binary sentiment set. No network, no install, smoke tests
  pass offline.
* ``source: "huggingface"`` — calls :func:`load_huggingface_dataset`
  to pull a real benchmark (e.g. ``glue/sst2``). Requires
  ``pip install datasets``. The download only happens if the user
  explicitly switches ``source`` (or ``use_huggingface``) on.

:func:`create_dataloaders` is the single entry point used by the
training and evaluation scripts. It honours ``dataset.source`` and
returns ``(train_loader, val_loader_or_None)``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def simple_tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


# (text, label_id) pairs. Two classes for a binary sentiment toy task.
TOY_SAMPLES: List[Tuple[str, int]] = [
    ("I love this movie, it was fantastic and wonderful", 0),
    ("Absolutely brilliant film, would watch again", 0),
    ("Great acting and a beautiful story", 0),
    ("What a delightful experience, truly enjoyable", 0),
    ("I hated this, it was boring and too long", 1),
    ("Terrible plot, the acting was bad", 1),
    ("Awful, I will never watch it again", 1),
    ("Waste of time, do not recommend", 1),
    ("Best movie of the year, superb direction", 0),
    ("Disappointing and dull from start to finish", 1),
]


def build_vocab(samples: Sequence[Tuple[str, int]], min_freq: int = 1) -> dict:
    counter: Counter = Counter()
    for text, _ in samples:
        counter.update(simple_tokenize(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.items():
        if freq >= min_freq and word not in vocab:
            vocab[word] = len(vocab)
    return vocab


class ToyTextDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[str, int]] = None,
        vocab: dict = None,
        max_len: int = 16,
    ):
        self.samples = list(samples) if samples is not None else list(TOY_SAMPLES)
        self.vocab = vocab or build_vocab(self.samples)
        self.max_len = max_len

    @property
    def num_classes(self) -> int:
        return max(label for _, label in self.samples) + 1

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> List[int]:
        ids = [self.vocab.get(tok, self.vocab["<unk>"]) for tok in simple_tokenize(text)]
        ids = ids[: self.max_len]
        if len(ids) < self.max_len:
            ids = ids + [self.vocab["<pad>"]] * (self.max_len - len(ids))
        return ids

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        text, label = self.samples[idx]
        return torch.tensor(self.encode(text), dtype=torch.long), int(label)


def make_dataloader(batch_size: int = 4, shuffle: bool = True) -> DataLoader:
    ds = ToyTextDataset()
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ---------------------------------------------------------------------------
# HuggingFace dataset adapter (opt-in)
# ---------------------------------------------------------------------------


class HFDatasetAdapter(Dataset):
    """Wrap a HuggingFace ``datasets.Dataset`` into a torch ``Dataset``.

    The adapter is intentionally minimal: it tokenises on-the-fly with
    the same :func:`simple_tokenize` + ``vocab`` as the toy dataset so
    downstream models see a consistent ``[B, L]`` long-tensor input.
    """

    def __init__(
        self,
        hf_rows,
        text_field: str,
        label_field: str,
        vocab: dict,
        max_len: int = 16,
    ):
        if text_field not in hf_rows.column_names:
            raise KeyError(
                f"text_field {text_field!r} not found in dataset columns "
                f"{hf_rows.column_names}"
            )
        if label_field not in hf_rows.column_names:
            raise KeyError(
                f"label_field {label_field!r} not found in dataset columns "
                f"{hf_rows.column_names}"
            )
        self.rows = hf_rows
        self.text_field = text_field
        self.label_field = label_field
        self.vocab = vocab
        self.max_len = max_len
        self._vocab_size = max(
            (int(v) for v in vocab.values()),
            default=1,
        ) + 1

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def num_classes(self) -> int:
        labels = [int(r[self.label_field]) for r in self.rows]
        return max(labels) + 1 if labels else 2

    def encode(self, text: str) -> List[int]:
        ids = [self.vocab.get(tok, self.vocab.get("<unk>", 1)) for tok in simple_tokenize(text or "")]
        ids = ids[: self.max_len]
        if len(ids) < self.max_len:
            ids = ids + [self.vocab.get("<pad>", 0)] * (self.max_len - len(ids))
        return ids

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.rows[idx]
        return (
            torch.tensor(self.encode(row[self.text_field]), dtype=torch.long),
            int(row[self.label_field]),
        )


def _try_import_datasets():
    try:
        import datasets  # type: ignore
    except Exception as exc:  # pragma: no cover - import error path
        raise ImportError(
            "HuggingFace 'datasets' is not installed. Install it with: "
            "pip install datasets"
        ) from exc
    return datasets


def load_huggingface_dataset(config: dict):
    """Build (train_loader, val_loader_or_None) from a HuggingFace dataset.

    Reads the ``dataset`` block of the project config. The function
    never imports ``datasets`` at module load time; it is only invoked
    when ``source == "huggingface"`` or ``use_huggingface`` is true.

    Required config keys (under ``dataset:``):

    * ``hf_path`` (str)
    * ``hf_name`` (str | None)
    * ``text_field`` (str)
    * ``label_field`` (str)
    * ``train_split`` (str)
    * ``validation_split`` (str | None)
    * ``max_samples`` (int, optional truncation for fast iteration)
    * ``cache_dir`` (str | None, passed through to ``load_dataset``)
    * ``batch_size`` (int, at the top level of config, used for the loader)
    """
    datasets = _try_import_datasets()

    dataset_cfg = config.get("dataset", {}) if isinstance(config, dict) else {}
    hf_path = dataset_cfg.get("hf_path")
    if not hf_path:
        raise ValueError(
            "dataset.hf_path is required when source='huggingface'. "
            "Check configs/default.yaml or regenerate the project."
        )
    hf_name = dataset_cfg.get("hf_name") or None
    text_field = dataset_cfg.get("text_field", "text")
    label_field = dataset_cfg.get("label_field", "label")
    train_split = dataset_cfg.get("train_split", "train")
    validation_split = dataset_cfg.get("validation_split")
    max_samples = int(dataset_cfg.get("max_samples", 0) or 0)
    cache_dir = dataset_cfg.get("cache_dir") or None
    batch_size = int((config or {}).get("training", {}).get("batch_size", 4))

    load_kwargs = {"cache_dir": cache_dir} if cache_dir else {}
    if hf_name:
        ds_dict = datasets.load_dataset(hf_path, hf_name, **load_kwargs)
    else:
        ds_dict = datasets.load_dataset(hf_path, **load_kwargs)

    if train_split not in ds_dict:
        raise KeyError(
            f"train_split {train_split!r} not in dataset splits "
            f"{list(ds_dict.keys())}"
        )
    train_rows = ds_dict[train_split]
    if max_samples and len(train_rows) > max_samples:
        train_rows = train_rows.select(range(max_samples))

    val_rows = None
    if validation_split and validation_split in ds_dict:
        v = ds_dict[validation_split]
        if max_samples and len(v) > max_samples:
            v = v.select(range(max_samples))
        val_rows = v

    # Validate text_field / label_field up front so the operator gets a
    # clear error pointing at the config, not a KeyError on the first
    # vocab row. We tolerate rows that look like HF Datasets (have
    # ``column_names``) and also plain mappings.
    if hasattr(train_rows, "column_names"):
        columns = list(train_rows.column_names)
    else:
        # best effort: peek at the first row
        try:
            first = train_rows[0]
        except Exception as exc:
            raise KeyError(
                f"could not inspect dataset rows to validate "
                f"text_field/label_field: {exc}"
            ) from exc
        columns = list(first.keys()) if isinstance(first, dict) else []
    if text_field not in columns:
        raise KeyError(
            f"text_field {text_field!r} not found in dataset columns "
            f"{columns}. Edit configs/default.yaml: dataset.text_field."
        )
    if label_field not in columns:
        raise KeyError(
            f"label_field {label_field!r} not found in dataset columns "
            f"{columns}. Edit configs/default.yaml: dataset.label_field."
        )

    # Build vocab from the *training* text only, to stay close to the
    # toy-dataset path. This is a small white-space tokenizer; it does
    # not require numpy or sklearn.
    vocab_seed: List[Tuple[str, int]] = []
    for row in train_rows:
        vocab_seed.append((row[text_field] or "", 0))
    vocab = build_vocab(vocab_seed)

    train_ds = HFDatasetAdapter(train_rows, text_field, label_field, vocab)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = None
    if val_rows is not None:
        val_ds = HFDatasetAdapter(val_rows, text_field, label_field, vocab)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def create_dataloaders(config: dict) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Single entry point for train/eval.

    Honours ``dataset.source``:

    * ``"huggingface"`` (or ``use_huggingface: true``) → HF adapter
    * anything else (including missing key) → toy dataset
    """
    if not isinstance(config, dict):
        config = {}
    dataset_cfg = config.get("dataset", {}) or {}
    source = str(dataset_cfg.get("source", "toy")).lower()
    use_hf = bool(dataset_cfg.get("use_huggingface", False))
    if source == "huggingface" or use_hf:
        return load_huggingface_dataset(config)
    batch_size = int((config.get("training") or {}).get("batch_size", 4))
    return make_dataloader(batch_size=batch_size, shuffle=True), None
'''


_UTILS_PY = '''"""Small utilities for the generated project."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str = "configs/default.yaml") -> dict:
    p = Path(path)
    if not p.exists():
        # Allow running from the project root or from the src/ dir.
        alt = Path(__file__).resolve().parent.parent / path
        if alt.exists():
            p = alt
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
'''


_TRAIN_PY = '''"""Training entry point for the generated reproduction project."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from .dataset import create_dataloaders
from .model import Model
from .utils import load_config


def train_one_epoch(model, loader, optimizer, criterion, device, log_every: int = 1):
    model.train()
    total = 0.0
    steps = 0
    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device)
        y = torch.as_tensor(y, dtype=torch.long, device=device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        steps += 1
        if step % log_every == 0:
            print(f"  step {step:3d}  loss={loss.item():.4f}")
    return total / max(steps, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    dataset_cfg = cfg.get("dataset", {}) or {}

    batch_size = args.batch_size or int(train_cfg.get("batch_size", 4))
    epochs = args.epochs or int(train_cfg.get("epochs", 2))
    lr = args.lr or float(train_cfg.get("learning_rate", 1e-3))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    source = str(dataset_cfg.get("source", "toy")).lower()
    use_hf = bool(dataset_cfg.get("use_huggingface", False))
    effective_source = "huggingface" if (source == "huggingface" or use_hf) else "toy"
    print(
        f"dataset source: {effective_source} "
        f"(name={dataset_cfg.get('name', effective_source)})"
    )

    train_loader, _val_loader = create_dataloaders(cfg)
    dataset = train_loader.dataset
    vocab_size = dataset.vocab_size
    num_classes = dataset.num_classes
    print(f"vocab_size={vocab_size}  num_classes={num_classes}  "
          f"batch_size={batch_size}  epochs={epochs}  lr={lr}")

    model = Model(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embed_dim=int(model_cfg.get("embed_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.5)),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        print(f"epoch {epoch}/{epochs}")
        avg = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"  avg_loss={avg:.4f}")

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab_size": vocab_size,
            "num_classes": num_classes,
            "model_name": model.__class__.__name__,
        },
        ckpt_path,
    )
    print(f"saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
'''


_EVALUATE_PY = '''"""Lightweight evaluation script for the generated project."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from .dataset import create_dataloaders, make_dataloader
from .model import Model
from .utils import load_config


def evaluate(model, loader, device) -> dict:
    model.eval()
    correct = 0
    total = 0
    loss_total = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = model(x)
            loss_total += float(criterion(logits, y).item())
            preds = logits.argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
    return {
        "loss": loss_total / max(total, 1),
        "accuracy": correct / max(total, 1),
        "n": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    training_cfg = cfg.get("training", {})
    dataset_cfg = cfg.get("dataset", {}) or {}
    batch_size = int(training_cfg.get("batch_size", 4))

    source = str(dataset_cfg.get("source", "toy")).lower()
    use_hf = bool(dataset_cfg.get("use_huggingface", False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_loader = None
    if source == "huggingface" or use_hf:
        train_loader, val_loader = create_dataloaders(cfg)
        if val_loader is None:
            print("No validation split available.")
        loader = val_loader if val_loader is not None else train_loader
        ds = loader.dataset
    else:
        loader = make_dataloader(batch_size=batch_size, shuffle=False)
        ds = loader.dataset

    model = Model(
        vocab_size=ds.vocab_size,
        num_classes=ds.num_classes,
        embed_dim=int(model_cfg.get("embed_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.5)),
    ).to(device)

    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["state_dict"])
        print(f"loaded checkpoint from {ckpt}")
    else:
        print(f"WARNING: checkpoint not found at {ckpt}, evaluating untrained model")

    metrics = evaluate(model, loader, device)
    print(f"eval: {metrics}")


if __name__ == "__main__":
    main()
'''


_CONFIG_YAML = '''# Default configuration for the generated reproduction project.
# This file is intentionally small; the goal is a working skeleton, not
# a faithful reproduction of the original paper's hyperparameters.
#
# Dataset modes
# -------------
# * source: "toy"          -> built-in in-memory dataset (default, offline)
# * source: "huggingface"  -> load a real benchmark via the `datasets`
#                             library. Requires: pip install datasets
# Switch source/use_huggingface manually; the generator does not
# auto-download anything.

model:
  embed_dim: 128
  num_filters: 128
  kernel_sizes: [3, 4, 5]
  dropout: 0.5

training:
  batch_size: 4
  epochs: 2
  learning_rate: 0.001
  optimizer: adam

dataset:
  source: "toy"
  name: "toy"
  use_huggingface: false
  max_samples: 128
  text_field: "text"
  label_field: "label"
  train_split: "train"
  validation_split: null
  cache_dir: null
'''


def _build_config_yaml(spec: Optional[DatasetSpec]) -> str:
    """Render the per-project config, filling dataset fields from ``spec``."""
    base = yaml.safe_load(_CONFIG_YAML)
    if spec is not None:
        ds = base.setdefault("dataset", {})
        ds["name"] = spec.canonical_name
        ds["hf_path"] = spec.hf_path
        ds["hf_name"] = spec.hf_name
        ds["text_field"] = spec.text_field
        ds["label_field"] = spec.label_field
        ds["train_split"] = spec.train_split
        ds["validation_split"] = spec.validation_split
        ds["num_classes"] = spec.num_classes
        ds["notes"] = spec.notes
    # Always keep the safe defaults.
    base["dataset"]["source"] = "toy"
    base["dataset"]["use_huggingface"] = False
    return yaml.safe_dump(base, sort_keys=False, allow_unicode=True)


def _dataset_registry_py(spec: Optional[DatasetSpec]) -> str:
    """Render the generated ``src/dataset_registry.py`` content."""
    header = '''"""Auto-generated dataset registry for this reproduction project.

This file is the per-project copy of the matched :class:`DatasetSpec`
from the main Paper2Code ``app.dataset_registry``. The constant
``DATASET_SPEC`` is ``None`` if no supported dataset was matched, in
which case the toy dataset is used.

Switching to the real dataset
-----------------------------

1. Install the optional dependency (only required for HF mode):
       pip install datasets
2. Edit ``configs/default.yaml``:
       dataset:
         source: "huggingface"   # was "toy"
         use_huggingface: true
3. Re-run training:
       python -m src.train --config configs/default.yaml

By default this project stays on the toy dataset and never downloads
anything from the network.
"""
'''
    if spec is None:
        body = "DATASET_SPEC = None\n"
        body += '"""No supported HuggingFace dataset was matched for this paper."""\n'
        return header + "\n" + body

    spec_dict = spec.to_dict()
    body_lines: List[str] = []
    body_lines.append("DATASET_SPEC = {")
    for k, v in spec_dict.items():
        if isinstance(v, str):
            body_lines.append(f'    {k!r}: {v!r},')
        elif v is None:
            body_lines.append(f'    {k!r}: None,')
        elif isinstance(v, list):
            body_lines.append(f"    {k!r}: {list(v)!r},")
        else:
            body_lines.append(f"    {k!r}: {v!r},")
    body_lines.append("}")
    body_lines.append("")
    return header + "\n" + "\n".join(body_lines) + "\n"


_REPO_README = '''# __PROJECT_TITLE__

This project was auto-generated by **Paper2Code-Agent** as a minimal
reproduction skeleton. It is **not** a faithful re-implementation of
the original paper: see `reproduction_report.md` for assumptions and
limitations.

## Layout

```
.
├── README.md
├── configs/
│   └── default.yaml
├── data/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── dataset_registry.py
│   ├── evaluate.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
├── tests/
│   └── test_smoke.py
└── reproduction_report.md
```

## Quick start (toy dataset, offline)

```bash
# Train for a few epochs on the built-in toy dataset
python -m src.train --config configs/default.yaml

# Evaluate the trained checkpoint
python -m src.evaluate --config configs/default.yaml --checkpoint checkpoints/model.pt

# Run the smoke tests
pytest tests/test_smoke.py -q
```

## Dataset Modes

The generated project ships with **two data sources**, selected by the
`dataset:` block in `configs/default.yaml`.

### Default: `toy`

* `dataset.source: "toy"` (default), `use_huggingface: false`
* Uses `ToyTextDataset` in `src/dataset.py` (10 hand-written samples).
* No network, no install. Smoke test runs in <1s.
* Best for sanity-checking the pipeline end-to-end.

### Optional: `huggingface`

* The main project recognises a small set of common NLP text
  classification benchmarks. If `paper_info.json` mentions one, it is
  recorded in `src/dataset_registry.py` as `DATASET_SPEC` and the
  matching fields are written into `configs/default.yaml`.
* **The generator does NOT download anything.** To use the real data:

  ```yaml
  # configs/default.yaml
  dataset:
    source: "huggingface"   # was "toy"
    use_huggingface: true
    max_samples: 512        # optional truncation for fast iteration
    # hf_path / hf_name / text_field / label_field already set by the
    # generator; tweak if you need to.
  ```

  ```bash
  pip install datasets
  python -m src.train --config configs/default.yaml
  python -m src.evaluate --config configs/default.yaml --checkpoint checkpoints/model.pt
  ```

* If `datasets` is not installed, the project will raise a clear
  `ImportError: HuggingFace 'datasets' is not installed. Install it with: pip install datasets`.
* The smoke test does not depend on the real dataset; switching to HF
  mode never breaks `pytest tests/test_smoke.py`.

### Recognised datasets (in this MVP)

| Canonical name | HuggingFace path | Notes |
| --- | --- | --- |
| SST-2   | `glue` / `sst2`         | binary sentiment |
| MRPC    | `glue` / `mrpc`         | pair input, sentence1 only in MVP |
| AG News | `ag_news`               | 4-class news topic |
| IMDB    | `imdb`                  | binary sentiment, long reviews truncated |
| TREC    | `trec`                  | 6-class question, uses `coarse_label` |
| Yelp Polarity | `yelp_polarity`    | binary review polarity |
| DBpedia 14 | `dbpedia_14`           | 14-class ontology |

If `paper_info.json` does not list any of the above, `DATASET_SPEC` is
`None` and the toy dataset is used.

## Notes

* The default toy dataset is intentionally tiny and in-memory. Real
  benchmarks should be plugged in by switching `dataset.source` to
  `"huggingface"` (see above).
* The model is a small text classifier (TextCNN by default). Other
  architectures (BiLSTM, vanilla Transformer) are also supported.
* Hyperparameters in `configs/default.yaml` are best-effort guesses,
  not the original paper's values.

## Reproduction Quality Evaluation

You can score this generated project with Paper2Code-Agent's offline
reproduction evaluator. It inspects the layout, PaperInfo coverage,
generated code, and (optionally) runs the smoke test, training, and
evaluation. The default mode is **toy** — no network, no LLM, no real
HuggingFace download.

```bash
# CLI / programmatic
from app.reproduction_evaluator import evaluate_reproduction_project
score = evaluate_reproduction_project(".")
print(score.total_score, score.grade)
```

```bash
# REST API
curl -X POST http://localhost:8000/evaluate-reproduction \\
  -H 'Content-Type: application/json' \\
  -d '{"project_dir": ".", "run_tests": true, "run_train": true, "run_evaluate": true, "timeout_seconds": 120}'
```

The evaluator writes `reproduction_score.json` and
`reproduction_score.md` in this directory and appends a
`## Reproduction Score` section to `reproduction_report.md`.

The seven dimensions (with weights) are:

* `project_structure` (0.15) — key files present
* `paperinfo_coverage` (0.20) — non-empty fields in `paper_info.json`
* `code_component` (0.15) — static check for model / dataset / train / evaluate components
* `architecture_align` (0.15) — `model.py` matches `paper_info.model_name`
* `dataset_adapter` (0.10) — toy default + dataset registry + spec
* `runtime_smoke` (0.15) — runs `pytest tests/test_smoke.py`
* `readiness` (0.10) — runs `python -m src.train` and `python -m src.evaluate`

Total score bands: A ≥0.85, B ≥0.70, C ≥0.55, D ≥0.40, F <0.40.

If any of the runtime scores come out low, see the
`reproduction_score.md` "Recommendations" section for concrete next
steps (e.g. extend `_SPECS` in `app/dataset_registry.py` for an
unrecognised dataset, or edit `paper_info.json` to add a clearer
`model_name`).
'''


_DATA_README = '''# Data

This directory is a placeholder for datasets. The MVP uses an
in-memory toy dataset defined in `src/dataset.py`, so no external
downloads are required.

To use a real dataset:

1. Edit `configs/default.yaml` and switch `dataset.source` to
   `"huggingface"` (and `use_huggingface: true`).
2. Install the optional dependency: `pip install datasets`.
3. Re-run training: `python -m src.train --config configs/default.yaml`.

The recognised HuggingFace datasets are listed in
`src/dataset_registry.py` (variable `DATASET_SPEC`).
'''


_SRC_INIT = '"""Generated reproduction package."""\n'

# A second copy used by the BERT fallback to reach Transformer source.
_TRANSFORMER_STUB = _TRANSFORMER_PY


_SMOKE_TEST_PY = '''"""Smoke tests for the generated reproduction project.

These are intentionally small and dependency-free so the project can
self-verify immediately after generation.
"""

from __future__ import annotations

import torch

from src.dataset import ToyTextDataset, make_dataloader
from src.model import Model


def test_model_forward_shape():
    ds = ToyTextDataset()
    model = Model(vocab_size=ds.vocab_size, num_classes=ds.num_classes)
    x, y = next(iter(make_dataloader(batch_size=2, shuffle=False)))
    logits = model(x)
    assert logits.shape == (2, ds.num_classes), f"unexpected logits shape: {logits.shape}"
    assert logits.dtype == torch.float32


def test_model_initialization():
    ds = ToyTextDataset()
    model = Model(vocab_size=ds.vocab_size, num_classes=ds.num_classes)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0


def test_one_optim_step():
    ds = ToyTextDataset()
    model = Model(vocab_size=ds.vocab_size, num_classes=ds.num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    x, y = next(iter(make_dataloader(batch_size=4, shuffle=True)))
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, torch.as_tensor(y, dtype=torch.long))
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss).item()
'''


# ---------------------------------------------------------------------------
# Generation entry point
# ---------------------------------------------------------------------------


def _project_dir_name(paper: PaperInfo) -> str:
    base = paper.model_name or "model"
    return safe_project_name(f"{base}_reproduction")


def _build_reproduction_plan(paper: PaperInfo) -> str:
    """Build a Markdown reproduction plan read by the Claude Code runner."""
    datasets = ", ".join(paper.dataset) if paper.dataset else "_unspecified_"
    metrics = ", ".join(paper.metrics) if paper.metrics else "_unspecified_"
    return (
        f"# Reproduction Plan\n\n"
        f"_Auto-generated by Paper2Code-Agent. Read this together with `paper_info.json`._\n\n"
        f"## Target\n\n"
        f"- **Title**: {paper.title}\n"
        f"- **Model**: {paper.model_name}\n"
        f"- **Architecture**: {paper.model_architecture or '_unspecified_'}\n"
        f"- **Task**: {paper.task_type}\n"
        f"- **Datasets (paper)**: {datasets}\n"
        f"- **Loss**: {paper.loss_function}\n"
        f"- **Metrics**: {metrics}\n"
        f"- **Optimizer**: {paper.optimizer}\n"
        f"- **Batch size**: {paper.batch_size}\n"
        f"- **Epochs**: {paper.epochs}\n"
        f"- **Learning rate**: {paper.learning_rate}\n\n"
        f"## Assumptions (from the generator)\n\n"
        + ("\n".join(f"- {a}" for a in paper.reproduction_assumptions) + "\n\n" if paper.reproduction_assumptions else "None.\n\n")
        + "## Known gaps (from the generator)\n\n"
        + ("\n".join(f"- {g}" for g in paper.unsupported_or_unclear_parts) + "\n\n" if paper.unsupported_or_unclear_parts else "None.\n\n")
        + "## Steps for the reproduction agent\n\n"
        "1. Read `paper_info.json`, `configs/default.yaml`, `reproduction_report.md`.\n"
        "2. Inspect `src/model.py`, `src/dataset.py`, `src/train.py`, `src/evaluate.py`.\n"
        "3. Improve the implementation to better match `paper_info.json` (architecture, loss, metrics).\n"
        "4. Run `pytest tests/test_smoke.py -q` and fix any failures.\n"
        "5. Run `python -m src.train --config configs/default.yaml` and confirm it finishes.\n"
        "6. Append a summary of changes to `claude_code_run_log.md` and `reproduction_report.md`.\n"
    )


def generate_pytorch_project(
    paper: PaperInfo,
    output_root: str = "generated_projects",
) -> GeneratedProjectInfo:
    """Generate a runnable PyTorch project under ``output_root``.

    Parameters
    ----------
    paper:
        Structured paper information.
    output_root:
        Directory in which the generated project directory is created.
        Defaults to ``generated_projects`` relative to the CWD.

    Returns
    -------
    GeneratedProjectInfo
    """
    ensure_dir(output_root)
    project_name = _project_dir_name(paper)
    project_dir = ensure_dir(Path(output_root) / project_name)

    # Match a real dataset adapter if possible. Does not download
    # anything; just maps ``paper.dataset`` to a :class:`DatasetSpec`.
    spec = match_dataset_spec(paper.dataset)

    # --- directories
    (project_dir / "configs").mkdir(exist_ok=True)
    (project_dir / "data").mkdir(exist_ok=True)
    (project_dir / "src").mkdir(exist_ok=True)
    (project_dir / "tests").mkdir(exist_ok=True)

    # --- files
    files: List[Path] = []
    files.append(_write(project_dir / "README.md", _REPO_README.replace("__PROJECT_TITLE__", project_name)))
    files.append(_write(project_dir / "configs" / "default.yaml", _build_config_yaml(spec)))
    files.append(_write(project_dir / "data" / "README.md", _DATA_README))
    files.append(_write(project_dir / "src" / "__init__.py", _SRC_INIT))
    files.append(_write(project_dir / "src" / "model.py", _model_template(paper)))
    # A copy of the Transformer source so the BERT fallback can import it.
    files.append(_write(project_dir / "src" / "_transformer.py", _TRANSFORMER_STUB))
    files.append(_write(project_dir / "src" / "dataset.py", _DATASET_PY))
    files.append(_write(project_dir / "src" / "dataset_registry.py", _dataset_registry_py(spec)))
    files.append(_write(project_dir / "src" / "train.py", _TRAIN_PY))
    files.append(_write(project_dir / "src" / "evaluate.py", _EVALUATE_PY))
    files.append(_write(project_dir / "src" / "utils.py", _UTILS_PY))
    files.append(_write(project_dir / "tests" / "test_smoke.py", _SMOKE_TEST_PY))
    # Machine-readable paper info + a human-readable reproduction plan.
    # These are read by the Claude Code runner.
    paper_info_path = project_dir / "paper_info.json"
    paper_info_path.write_text(
        paper.model_dump_json(indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    files.append(paper_info_path)
    files.append(_write(project_dir / "reproduction_plan.md", _build_reproduction_plan(paper)))

    return GeneratedProjectInfo(
        project_name=project_name,
        output_dir=str(project_dir),
        files_created=[str(p.relative_to(project_dir)) for p in files],
        smoke_test_command=f"cd {project_dir} && pytest tests/test_smoke.py -q",
        report_path=str(project_dir / "reproduction_report.md"),
    )


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path
