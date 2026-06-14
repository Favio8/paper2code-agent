"""Tests that the generated project wires up the dataset registry correctly.

We generate a project for a PaperInfo whose ``dataset`` field mentions
SST-2, then assert:

* ``src/dataset_registry.py`` exists and contains the matched spec.
* ``configs/default.yaml`` has the dataset block with the right values,
  and the *defaults* are still ``source: "toy"`` and
  ``use_huggingface: false``.
* The smoke test still passes (run via subprocess).

We also cover the "no match" case (an unknown dataset name) and
assert that the generated project falls back to a None spec but
still produces a working toy-mode project.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from app.code_generator import generate_pytorch_project
from app.schemas import PaperInfo


def _sst2_paper() -> PaperInfo:
    return PaperInfo(
        title="Convolutional Neural Networks for Sentence Classification",
        abstract="A CNN model trained on SST-2.",
        task_type="text classification",
        domain="nlp",
        model_name="TextCNN",
        model_architecture="Embedding -> Conv1d -> max-pool -> linear",
        dataset=["SST-2"],
        loss_function="cross_entropy",
        metrics=["accuracy"],
        optimizer="adam",
        batch_size=4,
        epochs=1,
        learning_rate=1e-3,
    )


def _unknown_paper() -> PaperInfo:
    return PaperInfo(
        title="Some Paper on an unknown dataset",
        abstract="A model evaluated on a custom benchmark.",
        task_type="text classification",
        domain="nlp",
        model_name="TextCNN",
        model_architecture="...",
        dataset=["CustomBenchmark"],
        metrics=["accuracy"],
        batch_size=4,
        epochs=1,
        learning_rate=1e-3,
    )


def _load_yaml(project_dir: Path) -> dict:
    with open(project_dir / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Matched dataset
# ---------------------------------------------------------------------------


def test_generated_project_contains_dataset_registry_py(tmp_path: Path):
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    p = Path(project.output_dir) / "src" / "dataset_registry.py"
    assert p.is_file()


def test_dataset_registry_contains_glue_and_sst2(tmp_path: Path):
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    text = (Path(project.output_dir) / "src" / "dataset_registry.py").read_text(encoding="utf-8")
    assert "DATASET_SPEC" in text
    assert "'glue'" in text
    assert "'sst2'" in text
    assert "SST-2" in text


def test_config_yaml_dataset_source_defaults_to_toy(tmp_path: Path):
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    cfg = _load_yaml(Path(project.output_dir))
    assert cfg["dataset"]["source"] == "toy"


def test_config_yaml_use_huggingface_defaults_to_false(tmp_path: Path):
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    cfg = _load_yaml(Path(project.output_dir))
    assert cfg["dataset"]["use_huggingface"] is False


def test_config_yaml_text_field_for_sst2(tmp_path: Path):
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    cfg = _load_yaml(Path(project.output_dir))
    assert cfg["dataset"]["text_field"] == "sentence"
    assert cfg["dataset"]["label_field"] == "label"
    assert cfg["dataset"]["hf_path"] == "glue"
    assert cfg["dataset"]["hf_name"] == "sst2"
    assert cfg["dataset"]["train_split"] == "train"
    assert cfg["dataset"]["validation_split"] == "validation"


def test_config_yaml_max_samples_present(tmp_path: Path):
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    cfg = _load_yaml(Path(project.output_dir))
    assert "max_samples" in cfg["dataset"]
    assert cfg["dataset"]["max_samples"] >= 1


# ---------------------------------------------------------------------------
# No match -> toy fallback
# ---------------------------------------------------------------------------


def test_unknown_dataset_yields_none_spec(tmp_path: Path):
    project = generate_pytorch_project(_unknown_paper(), output_root=str(tmp_path))
    text = (Path(project.output_dir) / "src" / "dataset_registry.py").read_text(encoding="utf-8")
    assert "DATASET_SPEC = None" in text


def test_unknown_dataset_config_still_toy(tmp_path: Path):
    project = generate_pytorch_project(_unknown_paper(), output_root=str(tmp_path))
    cfg = _load_yaml(Path(project.output_dir))
    assert cfg["dataset"]["source"] == "toy"
    assert cfg["dataset"]["use_huggingface"] is False


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


@pytest.fixture
def _skip_if_torch_missing():
    pytest.importorskip("torch")
    pytest.importorskip("pytest")


def test_generated_smoke_test_passes_for_matched_dataset(_skip_if_torch_missing, tmp_path: Path):
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    root = Path(project.output_dir)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_smoke.py", "-q"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, (
        "smoke test failed for matched dataset.\nSTDOUT:\n"
        + result.stdout
        + "\nSTDERR:\n"
        + result.stderr
    )


def test_generated_smoke_test_passes_for_unknown_dataset(_skip_if_torch_missing, tmp_path: Path):
    project = generate_pytorch_project(_unknown_paper(), output_root=str(tmp_path))
    root = Path(project.output_dir)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_smoke.py", "-q"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, (
        "smoke test failed for unknown dataset.\nSTDOUT:\n"
        + result.stdout
        + "\nSTDERR:\n"
        + result.stderr
    )


# ---------------------------------------------------------------------------
# Other PaperInfo.dataset forms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "paper_dataset",
    [["SST-2"], ["sst2"], ["AG News"], ["agnews"], ["IMDB"], ["TREC"], ["Yelp Polarity"], ["DBpedia 14"]],
)
def test_dataset_block_is_populated_for_all_recognised_inputs(tmp_path: Path, paper_dataset):
    paper = _sst2_paper()
    paper.dataset = list(paper_dataset)
    project = generate_pytorch_project(paper, output_root=str(tmp_path))
    cfg = _load_yaml(Path(project.output_dir))
    # Even for matched datasets, the defaults stay on toy.
    assert cfg["dataset"]["source"] == "toy"
    assert cfg["dataset"]["use_huggingface"] is False
    # And the spec is non-empty.
    text = (Path(project.output_dir) / "src" / "dataset_registry.py").read_text(encoding="utf-8")
    assert "DATASET_SPEC = None" not in text
