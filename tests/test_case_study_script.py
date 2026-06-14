"""Tests for the case study runner ``scripts/run_case_study.py``.

The script is the canonical "case study" entry point. These tests
exercise:

* script presence and importability,
* offline mode end-to-end (no network, no LLM, no Claude Code),
* the arxiv-mode safety guard (must require ``--allow-network``),
* that the generated bundle is JSON-serialisable and free of
  obvious secret shapes,
* that the ``--force`` semantics are consistent with the README.

We do not run the arxiv mode against a real arXiv id — that path
is documented in ``docs/case_studies/real_arxiv_case_template.md``
and is opt-in only.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_case_study.py"
SAMPLE_PAPER = REPO_ROOT / "examples" / "sample_paper_info.json"


def _import_script():
    """Import run_case_study as a module without executing main()."""
    spec = importlib.util.spec_from_file_location("run_case_study", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_case_study"] = mod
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


def test_run_case_study_function_exists():
    mod = _import_script()
    assert hasattr(mod, "run_case_study")
    assert callable(mod.run_case_study)


def test_main_function_exists():
    mod = _import_script()
    assert hasattr(mod, "main")
    assert callable(mod.main)


def test_casestudy_result_is_dataclass():
    mod = _import_script()
    result = mod.run_case_study(mode="offline")
    # No project_dir set in this failure path; we just want a
    # CaseStudyResult instance.
    assert isinstance(result, mod.CaseStudyResult)


def test_casestudy_result_is_json_serializable():
    mod = _import_script()
    result = mod.run_case_study(mode="offline")
    json.dumps(result.to_dict())  # must not raise


# ---------------------------------------------------------------------------
# Safety guards
# ---------------------------------------------------------------------------


def test_arxiv_mode_rejects_without_allow_network():
    mod = _import_script()
    result = mod.run_case_study(
        mode="arxiv", arxiv_id="1408.5882", allow_network=False
    )
    assert result.success is False
    assert "--allow-network" in result.message


def test_arxiv_mode_rejects_without_arxiv_id():
    mod = _import_script()
    result = mod.run_case_study(
        mode="arxiv", arxiv_id=None, allow_network=True
    )
    assert result.success is False
    assert "arxiv-id" in result.message or "--arxiv-id" in result.message


def test_unknown_mode_is_rejected():
    mod = _import_script()
    result = mod.run_case_study(mode="not-a-mode")
    assert result.success is False
    assert "unknown mode" in result.message.lower()


# ---------------------------------------------------------------------------
# Offline mode — end-to-end
# ---------------------------------------------------------------------------


def _skip_torch():
    pytest.importorskip("torch")


@pytest.fixture
def offline_dirs(tmp_path: Path):
    return tmp_path / "project", tmp_path / "output"


def test_offline_mode_generates_bundle(offline_dirs):
    """The full offline case study must produce a complete bundle
    in ``output_dir``, with no network calls."""
    _skip_torch()
    project_dir, output_dir = offline_dirs
    mod = _import_script()
    result = mod.run_case_study(
        mode="offline",
        sample_paper_info_path=SAMPLE_PAPER,
        project_dir=project_dir,
        output_dir=output_dir,
        force=True,
        timeout_seconds=240,
    )
    assert result.success, (
        f"case study failed: {result.message}\n"
        + "\n".join(f"- {s.name}: {s.message}" for s in result.steps if not s.ok)
    )
    # Bundle files.
    assert (output_dir / "case_summary.json").is_file()
    assert (output_dir / "paper_info.json").is_file()
    assert (output_dir / "reproduction_plan.md").is_file()
    assert (output_dir / "reproduction_report.md").is_file()
    assert (output_dir / "reproduction_score.json").is_file()
    assert (output_dir / "reproduction_score.md").is_file()
    assert (output_dir / "run_log.md").is_file()
    # Project files.
    assert (project_dir / "paper_info.json").is_file()
    assert (project_dir / "reproduction_score.json").is_file()
    # Score and grade are real.
    assert result.score is not None
    assert 0.0 <= result.score <= 1.0
    assert result.grade in {"A", "B", "C", "D", "F"}


def test_offline_mode_creates_case_summary_json(offline_dirs):
    _skip_torch()
    project_dir, output_dir = offline_dirs
    mod = _import_script()
    mod.run_case_study(
        mode="offline",
        sample_paper_info_path=SAMPLE_PAPER,
        project_dir=project_dir,
        output_dir=output_dir,
        force=True,
        timeout_seconds=240,
    )
    summary = json.loads((output_dir / "case_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "offline"
    assert summary["project_dir"] == str(project_dir)
    assert summary["output_dir"] == str(output_dir)
    assert 0.0 <= summary["score"] <= 1.0
    assert summary["grade"] in {"A", "B", "C", "D", "F"}


def test_offline_mode_creates_run_log(offline_dirs):
    _skip_torch()
    project_dir, output_dir = offline_dirs
    mod = _import_script()
    mod.run_case_study(
        mode="offline",
        sample_paper_info_path=SAMPLE_PAPER,
        project_dir=project_dir,
        output_dir=output_dir,
        force=True,
        timeout_seconds=240,
    )
    log_text = (output_dir / "run_log.md").read_text(encoding="utf-8")
    # Required sections.
    assert "Case Study Run Log" in log_text
    assert "mode" in log_text
    assert "Commands executed" in log_text
    # Each step in the log.
    for step_name in (
        "parse_sample",
        "generate_project",
        "smoke_test",
        "train",
        "evaluate",
        "reproduction_score",
    ):
        assert step_name in log_text, f"run_log.md missing step: {step_name}"


def test_run_log_redacts_secret_shapes(offline_dirs):
    """If a subprocess leaks a real-looking key, the run_log.md must
    redact it (defence in depth)."""
    _skip_torch()
    project_dir, output_dir = offline_dirs
    mod = _import_script()
    mod.run_case_study(
        mode="offline",
        sample_paper_info_path=SAMPLE_PAPER,
        project_dir=project_dir,
        output_dir=output_dir,
        force=True,
        timeout_seconds=240,
    )
    log_text = (output_dir / "run_log.md").read_text(encoding="utf-8")
    # No sk- / Bearer / ANTHROPIC_API_KEY=... shapes inside.
    bad = re.search(
        r"sk-[A-Za-z0-9_\-]{10,}|"
        r"sk-ant-[A-Za-z0-9_\-]{10,}|"
        r"ANTHROPIC_API_KEY\s*=\s*[A-Za-z0-9]{8,}|"
        r"Bearer\s+[A-Za-z0-9_\-\.]{10,}",
        log_text,
    )
    assert bad is None, f"run_log.md contains a secret shape: {bad.group(0)[:40]}"


def test_offline_mode_force_false_refuses_existing_dir(offline_dirs):
    _skip_torch()
    project_dir, output_dir = offline_dirs
    mod = _import_script()
    # Pre-create project_dir with a marker file.
    project_dir.mkdir(parents=True, exist_ok=True)
    marker = project_dir / "stale.txt"
    marker.write_text("stale", encoding="utf-8")
    result = mod.run_case_study(
        mode="offline",
        sample_paper_info_path=SAMPLE_PAPER,
        project_dir=project_dir,
        output_dir=output_dir,
        force=False,
        timeout_seconds=240,
    )
    assert result.success is False
    assert "--force" in result.message or "force" in result.message.lower()
    # Stale file is still there because we refused.
    assert marker.is_file()


def test_offline_mode_force_true_overwrites(offline_dirs):
    _skip_torch()
    project_dir, output_dir = offline_dirs
    mod = _import_script()
    project_dir.mkdir(parents=True, exist_ok=True)
    marker = project_dir / "stale.txt"
    marker.write_text("stale", encoding="utf-8")
    result = mod.run_case_study(
        mode="offline",
        sample_paper_info_path=SAMPLE_PAPER,
        project_dir=project_dir,
        output_dir=output_dir,
        force=True,
        timeout_seconds=240,
    )
    assert result.success
    assert not marker.exists()


# ---------------------------------------------------------------------------
# run_log.md contains the score and grade
# ---------------------------------------------------------------------------


def test_run_log_mentions_score_and_grade(offline_dirs):
    _skip_torch()
    project_dir, output_dir = offline_dirs
    mod = _import_script()
    result = mod.run_case_study(
        mode="offline",
        sample_paper_info_path=SAMPLE_PAPER,
        project_dir=project_dir,
        output_dir=output_dir,
        force=True,
        timeout_seconds=240,
    )
    log_text = (output_dir / "run_log.md").read_text(encoding="utf-8")
    assert "reproduction_score" in log_text
    assert result.grade in log_text
