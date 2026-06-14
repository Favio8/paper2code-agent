"""Tests for ``scripts/release_audit.py``.

The audit script is the source of truth for "is the repo ready to
tag a release?". These tests pin its behaviour:

* every check function returns a valid :class:`AuditItem` with one
  of ``pass``/``fail``/``skip``,
* the orchestrator produces a full 14-item report,
* the markdown / JSON writers round-trip the report,
* the public CLI runs cleanly with ``--skip-pytest`` and exits
  with the right status code.

The tests run the audit against the real repository (no mocking of
``REPO_ROOT``) so they double as a smoke test of the script on the
current commit.
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "release_audit.py"


def _import_script():
    spec = importlib.util.spec_from_file_location("release_audit_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit():
    return _import_script()


# ---------------------------------------------------------------------------
# Dataclass contracts
# ---------------------------------------------------------------------------


def test_audititem_rejects_unknown_status(audit):
    with pytest.raises(ValueError):
        audit.AuditItem(name="x", status="ok", evidence="...")


@pytest.mark.parametrize("status", ["pass", "fail", "skip"])
def test_audititem_accepts_valid_status(audit, status):
    item = audit.AuditItem(name="x", status=status, evidence="...")
    assert item.status == status


def test_auditreport_compute_overall_fail_when_any_fail(audit):
    report = audit.AuditReport(
        generated_at="2026-01-01T00:00:00+00:00",
        overall_status="pending",
        items=[
            audit.AuditItem(name="a", status="pass", evidence=""),
            audit.AuditItem(name="b", status="fail", evidence=""),
        ],
    )
    assert report.compute_overall() == "fail"


def test_auditreport_compute_overall_skip_when_no_pass(audit):
    report = audit.AuditReport(
        generated_at="2026-01-01T00:00:00+00:00",
        overall_status="pending",
        items=[audit.AuditItem(name="a", status="skip", evidence="")],
    )
    assert report.compute_overall() == "skip"


def test_auditreport_compute_overall_pass_when_only_passes(audit):
    report = audit.AuditReport(
        generated_at="2026-01-01T00:00:00+00:00",
        overall_status="pending",
        items=[audit.AuditItem(name="a", status="pass", evidence="")],
    )
    assert report.compute_overall() == "pass"


def test_auditreport_to_dict_round_trip(audit):
    report = audit.AuditReport(
        generated_at="2026-01-01T00:00:00+00:00",
        overall_status="pending",
        items=[
            audit.AuditItem(
                name="x", status="pass", evidence="ev", recommendation="rec"
            )
        ],
    )
    data = report.to_dict()
    assert data["items"][0]["name"] == "x"
    assert data["items"][0]["recommendation"] == "rec"
    # JSON-round-trippable.
    encoded = json.dumps(data)
    assert json.loads(encoded) == data


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def test_run_audit_returns_14_items(audit):
    report = audit.run_audit(skip_pytest=True)
    assert len(report.items) == 14
    counts = report.counts()
    assert sum(counts.values()) == 14


def test_run_audit_items_have_valid_status(audit):
    report = audit.run_audit(skip_pytest=True)
    for item in report.items:
        assert item.status in audit.VALID_STATUSES
        assert item.evidence, f"{item.name} has empty evidence"
        if item.status in ("fail", "skip"):
            assert item.recommendation, f"{item.name} ({item.status}) missing recommendation"


def test_run_audit_overall_status_consistent(audit):
    report = audit.run_audit(skip_pytest=True)
    assert report.overall_status == report.compute_overall()


# ---------------------------------------------------------------------------
# Per-check smoke
# ---------------------------------------------------------------------------


def test_check_required_files_returns_audititem(audit):
    item = audit.check_required_files()
    assert item.name == "required_files"
    assert item.status in audit.VALID_STATUSES


def test_check_readme_quality_returns_audititem(audit):
    item = audit.check_readme_quality()
    assert item.name == "readme_quality"
    assert item.status in audit.VALID_STATUSES


def test_check_doc_link_check_returns_audititem(audit):
    item = audit.check_doc_link_check()
    assert item.name == "doc_link_check"
    assert item.status in audit.VALID_STATUSES


def test_check_secret_scan_returns_audititem(audit):
    item = audit.check_secret_scan()
    assert item.name == "secret_scan"
    assert item.status in audit.VALID_STATUSES


def test_check_gitignore_returns_audititem(audit):
    item = audit.check_gitignore()
    assert item.name == "gitignore"
    assert item.status in audit.VALID_STATUSES


def test_check_python_imports_returns_audititem(audit):
    item = audit.check_python_imports()
    assert item.name == "python_imports"
    assert item.status in audit.VALID_STATUSES


def test_check_api_routes_returns_audititem(audit):
    item = audit.check_api_routes()
    assert item.name == "api_routes"
    assert item.status in audit.VALID_STATUSES


def test_check_scripts_help_returns_audititem(audit):
    item = audit.check_scripts_help()
    assert item.name == "scripts_help"
    assert item.status in audit.VALID_STATUSES


def test_check_offline_demo_smoke_returns_audititem(audit):
    item = audit.check_offline_demo_smoke()
    assert item.name == "offline_demo_smoke"
    assert item.status in audit.VALID_STATUSES


def test_check_docker_static_returns_audititem(audit):
    item = audit.check_docker_static()
    assert item.name == "docker_static"
    assert item.status in audit.VALID_STATUSES


def test_check_ci_config_returns_audititem(audit):
    item = audit.check_ci_config()
    assert item.name == "ci_config"
    assert item.status in audit.VALID_STATUSES


def test_check_pytest_skip_returns_skip(audit):
    item = audit.check_pytest(skip_pytest=True)
    assert item.name == "pytest"
    assert item.status == "skip"


def test_check_exaggeration_claims_returns_audititem(audit):
    item = audit.check_exaggeration_claims()
    assert item.name == "exaggeration_claims"
    assert item.status in audit.VALID_STATUSES


def test_check_large_files_returns_audititem(audit):
    item = audit.check_large_files()
    assert item.name == "large_files"
    assert item.status in audit.VALID_STATUSES


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def test_render_markdown_mentions_overall_status(audit):
    report = audit.run_audit(skip_pytest=True)
    md = audit._render_markdown(report)
    assert "Release Audit Report" in md
    assert f"Overall status: `{report.overall_status}`" in md
    assert "Summary:" in md


def test_render_markdown_includes_failures_section(audit):
    report = audit.run_audit(skip_pytest=True)
    md = audit._render_markdown(report)
    fails = [i for i in report.items if i.status == "fail"]
    if fails:
        assert "## Failures" in md
        for f in fails:
            assert f"`{f.name}`" in md


def test_render_markdown_includes_skipped_section(audit):
    report = audit.run_audit(skip_pytest=True)
    md = audit._render_markdown(report)
    skips = [i for i in report.items if i.status == "skip"]
    if skips:
        assert "## Skipped checks" in md


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_skip_pytest_runs_clean(audit, tmp_path):
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    exit_code = audit.main([
        "--skip-pytest",
        "--json-path", str(json_path),
        "--output", str(md_path),
    ])
    assert exit_code in (0, 1)
    assert json_path.is_file()
    assert md_path.is_file()


def test_cli_json_only_skips_markdown(audit, tmp_path):
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    exit_code = audit.main([
        "--skip-pytest",
        "--json-only",
        "--json-path", str(json_path),
        "--output", str(md_path),
    ])
    assert exit_code in (0, 1)
    assert json_path.is_file()
    assert not md_path.is_file()


def test_cli_writes_well_formed_json(audit, tmp_path):
    json_path = tmp_path / "audit.json"
    audit.main([
        "--skip-pytest",
        "--json-only",
        "--json-path", str(json_path),
    ])
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["overall_status"] in audit.VALID_STATUSES
    assert data["summary"]["pass"] + data["summary"]["fail"] + data["summary"]["skip"] == 14
    for item in data["items"]:
        assert item["status"] in audit.VALID_STATUSES
        assert "evidence" in item
