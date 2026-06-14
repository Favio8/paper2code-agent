"""Tests for app.reproduction_evaluator.

The evaluator is fully offline (no network, no LLM, no real HuggingFace
download). Tests build a tiny project on disk and exercise the
dimensions either statically (file-content checks) or via subprocess
(pytest / src.train / src.evaluate).

Subprocess-driven tests have a short timeout and skip when ``torch`` /
``pytest`` are not installed.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Tuple

import pytest
import yaml

from app.code_generator import generate_pytorch_project
from app.reproduction_evaluator import (
    REQUIRED_FILES,
    SCORE_MARKER_END,
    SCORE_MARKER_START,
    append_score_to_report,
    evaluate_reproduction_project,
    load_project_text_files,
    run_command,
    save_reproduction_score,
)
from app.schemas import PaperInfo, ScoreItem


# ---------------------------------------------------------------------------
# Fixtures: minimal generated project
# ---------------------------------------------------------------------------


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
        key_contributions=["CNN for sentence classification"],
        reproduction_assumptions=["toy dataset", "single epoch"],
        unsupported_or_unclear_parts=["full-scale training"],
        batch_size=4,
        epochs=1,
        learning_rate=1e-3,
    )


@pytest.fixture
def _skip_torch():
    pytest.importorskip("torch")
    pytest.importorskip("pytest")


@pytest.fixture
def generated_project(tmp_path: Path) -> Path:
    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    return Path(project.output_dir)


@pytest.fixture
def generated_project_with_report(tmp_path: Path) -> Path:
    """Generated project plus the reproduction_report.md that the API writes."""
    from app.report_generator import write_reproduction_report

    project = generate_pytorch_project(_sst2_paper(), output_root=str(tmp_path))
    write_reproduction_report(_sst2_paper(), project)
    return Path(project.output_dir)


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------


def test_run_command_success(tmp_path: Path):
    code, stdout, stderr = run_command(
        [sys.executable, "-c", "print('ok')"],
        cwd=tmp_path,
        timeout_seconds=10,
    )
    assert code == 0
    assert "ok" in stdout
    assert stderr == ""


def test_run_command_nonzero_exit(tmp_path: Path):
    code, _out, err = run_command(
        [sys.executable, "-c", "import sys; sys.exit(3)"],
        cwd=tmp_path,
        timeout_seconds=10,
    )
    assert code == 3


def test_run_command_binary_not_found(tmp_path: Path):
    code, _out, err = run_command(
        ["definitely-not-a-binary-xyz", "arg"],
        cwd=tmp_path,
        timeout_seconds=10,
    )
    assert code == -2
    assert "binary not found" in err


def test_run_command_timeout(tmp_path: Path):
    code, _out, err = run_command(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        cwd=tmp_path,
        timeout_seconds=1,
    )
    assert code == -1
    assert "timeout" in err


# ---------------------------------------------------------------------------
# load_project_text_files
# ---------------------------------------------------------------------------


def test_load_project_text_files(generated_project: Path):
    files = load_project_text_files(generated_project)
    assert "README.md" in files
    assert "paper_info.json" in files
    assert "src/model.py" in files
    assert "configs/default.yaml" in files
    assert all(isinstance(v, str) for v in files.values())


def test_load_project_text_files_missing(tmp_path: Path):
    files = load_project_text_files(tmp_path)
    # No project files exist; everything should map to empty string.
    assert all(v == "" for v in files.values())


# ---------------------------------------------------------------------------
# evaluate_reproduction_project on a real generated project (no runs)
# ---------------------------------------------------------------------------


def test_evaluate_returns_score_with_seven_dimensions(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False,
        run_train=False,
        run_evaluate=False,
    )
    names = [it.name for it in score.items]
    assert names == [
        "project_structure",
        "paperinfo_coverage",
        "code_component",
        "architecture_align",
        "dataset_adapter",
        "runtime_smoke",
        "readiness",
    ]
    assert 0.0 <= score.total_score <= 1.0
    assert score.grade in {"A", "B", "C", "D", "F"}


def test_evaluate_total_score_equals_weighted_sum(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False,
        run_train=False,
        run_evaluate=False,
    )
    expected = sum(it.score * it.weight for it in score.items)
    assert abs(score.total_score - max(0.0, min(1.0, expected))) < 1e-9
    assert abs(sum(it.weight for it in score.items) - 1.0) < 1e-9


def test_evaluate_persists_files(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False,
        run_train=False,
        run_evaluate=False,
    )
    assert (generated_project / "reproduction_score.json").is_file()
    assert (generated_project / "reproduction_score.md").is_file()
    data = json.loads((generated_project / "reproduction_score.json").read_text(encoding="utf-8"))
    assert data["grade"] == score.grade
    assert data["total_score"] == pytest.approx(score.total_score)


def test_evaluate_appends_report_section(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False,
        run_train=False,
        run_evaluate=False,
    )
    report = (generated_project / "reproduction_report.md").read_text(encoding="utf-8")
    assert SCORE_MARKER_START in report
    assert SCORE_MARKER_END in report
    assert "## Reproduction Score" in report
    assert f"grade {score.grade}" in report


def test_evaluate_append_is_idempotent(generated_project: Path):
    """Calling evaluate twice should not double the report section."""
    evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    report = (generated_project / "reproduction_report.md").read_text(encoding="utf-8")
    assert report.count(SCORE_MARKER_START) == 1
    assert report.count(SCORE_MARKER_END) == 1


def test_evaluate_recommendations_are_strings(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    assert score.recommendations
    assert all(isinstance(r, str) for r in score.recommendations)


# ---------------------------------------------------------------------------
# Static dimension behaviour
# ---------------------------------------------------------------------------


def test_project_structure_with_report_full(generated_project_with_report: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project_with_report),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    by_name = {it.name: it for it in score.items}
    assert by_name["project_structure"].score == 1.0


def test_project_structure_with_missing_files(tmp_path: Path):
    project_dir = tmp_path / "tiny"
    project_dir.mkdir()
    # Only a couple of files.
    (project_dir / "README.md").write_text("# Hello", encoding="utf-8")
    (project_dir / "paper_info.json").write_text("{}", encoding="utf-8")
    score = evaluate_reproduction_project(
        project_dir=str(project_dir),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    by_name = {it.name: it for it in score.items}
    assert 0.0 < by_name["project_structure"].score < 1.0
    assert any(w.startswith("missing") for w in by_name["project_structure"].warnings)


def test_paperinfo_coverage_full(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    by_name = {it.name: it for it in score.items}
    assert by_name["paperinfo_coverage"].score == 1.0


def test_paperinfo_coverage_with_empty_paper_info(tmp_path: Path):
    project_dir = tmp_path / "empty"
    project_dir.mkdir()
    (project_dir / "paper_info.json").write_text("{}", encoding="utf-8")
    score = evaluate_reproduction_project(
        project_dir=str(project_dir),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    by_name = {it.name: it for it in score.items}
    assert by_name["paperinfo_coverage"].score < 0.5
    assert by_name["paperinfo_coverage"].passed is False


def test_architecture_align_textcnn(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    by_name = {it.name: it for it in score.items}
    # TextCNN → Conv1d in src/model.py
    assert by_name["architecture_align"].score >= 0.5
    assert by_name["architecture_align"].passed is True


def test_dataset_adapter_toy_mode(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    by_name = {it.name: it for it in score.items}
    assert by_name["dataset_adapter"].score >= 0.5
    assert by_name["dataset_adapter"].passed is True


# ---------------------------------------------------------------------------
# Grade boundaries
# ---------------------------------------------------------------------------


def test_grade_boundaries():
    from app.reproduction_evaluator import _grade

    assert _grade(0.95) == "A"
    assert _grade(0.85) == "A"
    assert _grade(0.84) == "B"
    assert _grade(0.70) == "B"
    assert _grade(0.69) == "C"
    assert _grade(0.55) == "C"
    assert _grade(0.54) == "D"
    assert _grade(0.40) == "D"
    assert _grade(0.39) == "F"
    assert _grade(0.0) == "F"


# ---------------------------------------------------------------------------
# Subprocess path: full pipeline runs pytest
# ---------------------------------------------------------------------------


def test_runtime_smoke_passes_for_generated_project(_skip_torch, generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=True, run_train=False, run_evaluate=False,
        timeout_seconds=180,
    )
    by_name = {it.name: it for it in score.items}
    assert by_name["runtime_smoke"].score == 1.0
    assert by_name["runtime_smoke"].passed is True


# ---------------------------------------------------------------------------
# append_score_to_report
# ---------------------------------------------------------------------------


def test_append_score_to_report_creates_when_missing(tmp_path: Path):
    project_dir = tmp_path / "newproj"
    project_dir.mkdir()
    item = ScoreItem(
        name="project_structure",
        score=0.7,
        max_score=1.0,
        passed=True,
        evidence=["ok"],
        weight=0.15,
    )
    from app.reproduction_evaluator import ReproductionScore as _RS
    from datetime import datetime, timezone
    score = _RS(
        project_dir=str(project_dir),
        total_score=0.7,
        grade="B",
        items=[item],
        generated_at=datetime.now(timezone.utc).isoformat(),
        summary="ok",
        recommendations=["fine"],
    )
    append_score_to_report(project_dir, score)
    text = (project_dir / "reproduction_report.md").read_text(encoding="utf-8")
    assert SCORE_MARKER_START in text
    assert "Reproduction Score" in text


def test_save_reproduction_score_returns_paths(generated_project: Path):
    score = evaluate_reproduction_project(
        project_dir=str(generated_project),
        run_tests=False, run_train=False, run_evaluate=False,
    )
    json_path, md_path = save_reproduction_score(score)
    assert Path(json_path).is_file()
    assert Path(md_path).is_file()
    assert json_path.endswith("reproduction_score.json")
    assert md_path.endswith("reproduction_score.md")


def test_save_reproduction_score_for_missing_dir():
    from datetime import datetime, timezone
    from app.reproduction_evaluator import ReproductionScore as _RS
    score = _RS(
        project_dir="/this/does/not/exist",
        total_score=0.0,
        grade="F",
        items=[],
        generated_at=datetime.now(timezone.utc).isoformat(),
        summary="",
        recommendations=[],
    )
    assert save_reproduction_score(score) == ("", "")


# ---------------------------------------------------------------------------
# Sanity: required files list is stable
# ---------------------------------------------------------------------------


def test_required_files_includes_key_paths():
    for rel in (
        "README.md",
        "paper_info.json",
        "configs/default.yaml",
        "src/model.py",
        "src/dataset.py",
        "src/dataset_registry.py",
        "src/train.py",
        "src/evaluate.py",
        "tests/test_smoke.py",
    ):
        assert rel in REQUIRED_FILES
