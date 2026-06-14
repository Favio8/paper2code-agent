"""Tests for the code generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.code_generator import generate_pytorch_project
from app.schemas import PaperInfo


@pytest.fixture
def textcnn_paper() -> PaperInfo:
    return PaperInfo(
        title="Convolutional Neural Networks for Sentence Classification",
        abstract=(
            "We apply a simple CNN with pre-trained word vectors to sentence "
            "classification. We report results on MR and SST-2."
        ),
        task_type="text classification",
        domain="nlp",
        model_name="TextCNN",
        model_architecture="Embedding -> Conv1d -> max-pool -> linear",
        dataset=["MR", "SST-2"],
        loss_function="cross_entropy",
        metrics=["accuracy", "f1"],
        optimizer="adam",
        batch_size=32,
        epochs=2,
        learning_rate=1e-3,
        key_contributions=["Simple CNN with little tuning beats strong baselines."],
        reproduction_assumptions=["Toy dataset used."],
        unsupported_or_unclear_parts=["No real MR / SST-2 download."],
    )


def test_generates_project_dir(textcnn_paper: PaperInfo, tmp_path: Path):
    project = generate_pytorch_project(textcnn_paper, output_root=str(tmp_path))
    assert Path(project.output_dir).is_dir()
    # Project name should be model-name based.
    assert project.project_name.startswith("textcnn")


def test_key_files_exist(textcnn_paper: PaperInfo, tmp_path: Path):
    project = generate_pytorch_project(textcnn_paper, output_root=str(tmp_path))
    root = Path(project.output_dir)
    expected = [
        "README.md",
        "configs/default.yaml",
        "data/README.md",
        "src/__init__.py",
        "src/model.py",
        "src/dataset.py",
        "src/train.py",
        "src/evaluate.py",
        "src/utils.py",
        "tests/test_smoke.py",
        "paper_info.json",
        "reproduction_plan.md",
    ]
    for rel in expected:
        assert (root / rel).is_file(), f"missing: {rel}"


def test_paper_info_json_is_valid(textcnn_paper: PaperInfo, tmp_path: Path):
    import json

    project = generate_pytorch_project(textcnn_paper, output_root=str(tmp_path))
    raw = (Path(project.output_dir) / "paper_info.json").read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert parsed["title"] == textcnn_paper.title
    assert parsed["model_name"] == textcnn_paper.model_name


def test_reproduction_plan_mentions_paper(textcnn_paper: PaperInfo, tmp_path: Path):
    project = generate_pytorch_project(textcnn_paper, output_root=str(tmp_path))
    text = (Path(project.output_dir) / "reproduction_plan.md").read_text(encoding="utf-8")
    assert "Reproduction Plan" in text
    assert textcnn_paper.model_name in text


def test_generated_files_are_non_empty(textcnn_paper: PaperInfo, tmp_path: Path):
    project = generate_pytorch_project(textcnn_paper, output_root=str(tmp_path))
    root = Path(project.output_dir)
    for rel in project.files_created:
        content = (root / rel).read_text(encoding="utf-8")
        assert content.strip(), f"{rel} is empty"


def test_smoke_test_command_is_set(textcnn_paper: PaperInfo, tmp_path: Path):
    project = generate_pytorch_project(textcnn_paper, output_root=str(tmp_path))
    assert "pytest" in project.smoke_test_command
    assert "test_smoke.py" in project.smoke_test_command


def test_supports_multiple_architectures(tmp_path: Path):
    for model in ["TextCNN", "BiLSTM", "Transformer"]:
        paper = PaperInfo(
            title=f"{model} paper",
            abstract="abstract",
            task_type="text classification",
            domain="nlp",
            model_name=model,
            model_architecture="...",
            dataset=["toy_dataset"],
            metrics=["accuracy"],
            batch_size=4,
            epochs=1,
            learning_rate=1e-3,
        )
        project = generate_pytorch_project(paper, output_root=str(tmp_path))
        assert Path(project.output_dir, "src", "model.py").is_file()
