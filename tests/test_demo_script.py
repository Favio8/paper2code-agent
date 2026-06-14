"""Tests for the offline demo script ``scripts/run_demo_case.py``.

The script is the canonical "show me it works" command. These tests
make sure it imports, exposes a callable, and produces a real
generated project (including reproduction_score.json) when run with
``--skip-runtime`` (no subprocess train/evaluate). The runtime steps
are exercised by the demo case study doc, not by these tests.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_demo_case.py"


def _import_script():
    """Import run_demo_case as a module without executing main()."""
    spec = importlib.util.spec_from_file_location("run_demo_case", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_demo_case"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


def test_script_file_exists():
    assert SCRIPT_PATH.is_file(), f"missing {SCRIPT_PATH}"


def test_script_imports():
    mod = _import_script()
    assert mod is not None


def test_run_demo_case_function_exists():
    mod = _import_script()
    assert hasattr(mod, "run_demo_case")
    assert callable(mod.run_demo_case)


def test_main_function_exists():
    mod = _import_script()
    assert hasattr(mod, "main")
    assert callable(mod.main)


# ---------------------------------------------------------------------------
# Behaviour: --skip-runtime, no network, no LLM
# ---------------------------------------------------------------------------


def _skip_torch():
    pytest.importorskip("torch")


@pytest.fixture
def demo_output(tmp_path: Path) -> Path:
    out = tmp_path / "demo"
    return out


def test_run_demo_case_generates_project_with_score(demo_output: Path):
    """The lightest end-to-end run: skip runtime, just generate + score."""
    _skip_torch()
    mod = _import_script()
    result = mod.run_demo_case(
        sample_paper_info_path=REPO_ROOT / "examples" / "sample_paper_info.json",
        output_dir=demo_output,
        force=True,
        skip_runtime=True,
    )
    # Result is a DemoResult dataclass.
    assert result.project_dir == str(demo_output)
    assert result.success, (
        f"demo case failed: {result.message}\n"
        + "\n".join(
            f"- {s.name}: {s.message}" for s in result.steps if not s.ok
        )
    )
    # Files were written.
    assert (demo_output / "paper_info.json").is_file()
    assert (demo_output / "reproduction_report.md").is_file()
    assert (demo_output / "reproduction_score.json").is_file()
    assert (demo_output / "reproduction_score.md").is_file()
    # Score is a real dict.
    assert result.score is not None
    assert "total_score" in result.score
    assert 0.0 <= result.score["total_score"] <= 1.0
    assert result.score_markdown_path is not None
    # demo_case_summary.json is a small artefact; it should exist if the
    # CLI wrote it. We do not assert on it; the production code path
    # writes it from main(), not from run_demo_case().


def test_run_demo_case_rejects_missing_sample(tmp_path: Path):
    mod = _import_script()
    result = mod.run_demo_case(
        sample_paper_info_path=tmp_path / "does_not_exist.json",
        output_dir=tmp_path / "out",
        force=True,
        skip_runtime=True,
    )
    assert result.success is False
    assert "not found" in result.message or "sample_paper_info_path" in result.message


def test_run_demo_case_rejects_invalid_sample(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("not a paper info", encoding="utf-8")
    mod = _import_script()
    result = mod.run_demo_case(
        sample_paper_info_path=bad,
        output_dir=tmp_path / "out",
        force=True,
        skip_runtime=True,
    )
    assert result.success is False


def test_run_demo_case_force_overwrites(tmp_path: Path):
    """A second --force run on the same output dir should succeed and
    regenerate the project, not crash on a non-empty directory."""
    _skip_torch()
    mod = _import_script()
    out = tmp_path / "demo"
    first = mod.run_demo_case(
        sample_paper_info_path=REPO_ROOT / "examples" / "sample_paper_info.json",
        output_dir=out,
        force=True,
        skip_runtime=True,
    )
    assert first.success
    # Drop a stray file that should be cleared on --force.
    (out / "stale.txt").write_text("stale", encoding="utf-8")
    second = mod.run_demo_case(
        sample_paper_info_path=REPO_ROOT / "examples" / "sample_paper_info.json",
        output_dir=out,
        force=True,
        skip_runtime=True,
    )
    assert second.success
    assert not (out / "stale.txt").exists()


# ---------------------------------------------------------------------------
# Reproduction score is well-formed
# ---------------------------------------------------------------------------


def test_reproduction_score_json_well_formed(demo_output: Path):
    _skip_torch()
    mod = _import_script()
    mod.run_demo_case(
        sample_paper_info_path=REPO_ROOT / "examples" / "sample_paper_info.json",
        output_dir=demo_output,
        force=True,
        skip_runtime=True,
    )
    data = json.loads(
        (demo_output / "reproduction_score.json").read_text(encoding="utf-8")
    )
    assert data["grade"] in {"A", "B", "C", "D", "F"}
    assert 0.0 <= data["total_score"] <= 1.0
    # Seven dimensions.
    item_names = {it["name"] for it in data["items"]}
    assert item_names == {
        "project_structure",
        "paperinfo_coverage",
        "code_component",
        "architecture_align",
        "dataset_adapter",
        "runtime_smoke",
        "readiness",
    }


def test_reproduction_score_md_mentions_dimensions(demo_output: Path):
    _skip_torch()
    mod = _import_script()
    mod.run_demo_case(
        sample_paper_info_path=REPO_ROOT / "examples" / "sample_paper_info.json",
        output_dir=demo_output,
        force=True,
        skip_runtime=True,
    )
    text = (demo_output / "reproduction_score.md").read_text(encoding="utf-8")
    assert "Reproduction Score" in text
    assert "project_structure" in text
    assert "Total" in text
