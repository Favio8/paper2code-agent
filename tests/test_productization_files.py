"""Smoke tests for Phase 8 productization artefacts.

These tests check that the right files exist, that the README and
configurations are consistent, and that we have not accidentally
introduced any obviously bad default (like a real API key in code).

They do not:

* call the network,
* build Docker images,
* run the full demo pipeline (that lives in
  ``tests/test_demo_script.py``),
* require extra dependencies beyond what's already in
  ``requirements.txt``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# File presence
# ---------------------------------------------------------------------------


PRODUCTIZATION_FILES = (
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    ".github/workflows/ci.yml",
    "docs/architecture.md",
    "docs/demo_case_study.md",
    "docs/safety.md",
    "docs/development.md",
    "scripts/run_demo_case.py",
    "scripts/release_audit.py",
    "tests/test_release_audit.py",
    "RELEASE_CHECKLIST.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "LICENSE",
)


@pytest.mark.parametrize("rel", PRODUCTIZATION_FILES)
def test_productization_file_exists(rel: str):
    path = REPO_ROOT / rel
    assert path.is_file(), f"missing {rel}"


# ---------------------------------------------------------------------------
# Dockerfile
# ---------------------------------------------------------------------------


def test_dockerfile_uses_python_slim():
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^FROM python:3\.(10|11)-slim\b", text, re.MULTILINE), (
        "Dockerfile must use python:3.10-slim or python:3.11-slim"
    )


def test_dockerfile_sets_workdir_app():
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^WORKDIR\s+/app\b", text, re.MULTILINE)


def test_dockerfile_disables_bytecode_and_caches_pip():
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "PYTHONDONTWRITEBYTECODE" in text
    assert "PYTHONUNBUFFERED" in text
    assert "PIP_NO_CACHE_DIR" in text or "--no-cache-dir" in text


def test_dockerfile_exposes_ports():
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    # `EXPOSE` may be a single line ("EXPOSE 8000 8501") or two lines.
    assert "EXPOSE" in text
    expose_line = next(
        (line for line in text.splitlines() if line.strip().startswith("EXPOSE")),
        "",
    )
    assert "8000" in expose_line
    assert "8501" in expose_line


def test_dockerfile_default_extractor_is_mock():
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    # The default extractor must be set to mock in the image, so even
    # if the user forgets to set PAPER2CODE_EXTRACTOR we do not call
    # any LLM.
    assert re.search(r"PAPER2CODE_EXTRACTOR[= ]+mock", text)


# ---------------------------------------------------------------------------
# docker-compose
# ---------------------------------------------------------------------------


def test_compose_has_backend_and_frontend():
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "backend:" in text
    assert "frontend:" in text


def test_compose_default_extractor_is_mock():
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    # Either `PAPER2CODE_EXTRACTOR: mock` (no expansion) or
    # `PAPER2CODE_EXTRACTOR: ${PAPER2CODE_EXTRACTOR:-mock}` (with
    # fallback to mock) is fine.
    assert re.search(r"PAPER2CODE_EXTRACTOR[:= ]\s*(\$\{[^}]*:-)?mock", text)


def test_compose_mounts_generated_projects_and_cache():
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "./generated_projects:/app/generated_projects" in text
    assert "./.cache:/app/.cache" in text


def test_compose_backend_exposes_8000():
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "8000:8000" in text


def test_compose_frontend_exposes_8501_and_depends_on_backend():
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "8501:8501" in text
    assert "depends_on:" in text
    assert "backend" in text


# ---------------------------------------------------------------------------
# .dockerignore
# ---------------------------------------------------------------------------


def test_dockerignore_ignores_generated_and_cache():
    text = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "generated_projects" in text
    assert ".cache" in text
    assert "__pycache__" in text
    assert ".venv" in text
    assert ".env" in text


# ---------------------------------------------------------------------------
# GitHub Actions
# ---------------------------------------------------------------------------


def test_ci_workflow_uses_ubuntu_latest():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "runs-on: ubuntu-latest" in text


def test_ci_workflow_runs_pytest():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest" in text


def test_ci_workflow_uses_mock_extractor():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "PAPER2CODE_EXTRACTOR" in text
    assert re.search(r"PAPER2CODE_EXTRACTOR[:= ]\s*mock", text)


def test_ci_workflow_matrix_python():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python-version:" in text
    assert '"3.10"' in text
    assert '"3.11"' in text


# ---------------------------------------------------------------------------
# docs/
# ---------------------------------------------------------------------------


def test_docs_architecture_mentions_modules():
    text = (REPO_ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    for module in (
        "pdf_parser",
        "paper_extractor",
        "code_generator",
        "claude_code_runner",
        "reproduction_evaluator",
        "arxiv_fetcher",
    ):
        assert module in text, f"docs/architecture.md should mention {module}"


def test_docs_demo_case_study_mentions_sample():
    text = (REPO_ROOT / "docs" / "demo_case_study.md").read_text(encoding="utf-8")
    assert "sample_paper_info.json" in text
    assert "run_demo_case" in text


def test_docs_safety_mentions_keys_and_runner():
    text = (REPO_ROOT / "docs" / "safety.md").read_text(encoding="utf-8")
    assert "API key" in text or "API keys" in text
    assert "claude" in text.lower()


def test_docs_development_mentions_install_and_test():
    text = (REPO_ROOT / "docs" / "development.md").read_text(encoding="utf-8")
    assert "pip install" in text
    assert "pytest" in text
    assert "uvicorn" in text
    assert "streamlit" in text


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


def test_readme_has_one_liner_intro():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Paper2Code-Agent" in text
    # English one-liner.
    assert "PyTorch" in text
    assert "Reproduction Score" in text


def test_readme_has_mermaid_architecture():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in text
    assert "flowchart" in text


def test_readme_has_demo_workflow():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Demo Workflow" in text
    # All 7 steps from the spec.
    for needle in (
        "Start the backend",
        "Start the frontend",
        "Enter arXiv ID",
        "Generate project",
        "Prepare Claude Code prompt",
        "Evaluate reproduction",
        "View score",
    ):
        assert needle in text, f"Demo Workflow missing: {needle}"


def test_readme_has_docker_quick_start():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docker compose" in text
    assert "Docker" in text


def test_readme_has_scope_and_limitations():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Scope and Limitations" in text
    assert "NLP" in text


# ---------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------


def test_streamlit_reads_backend_url_env_var():
    text = (REPO_ROOT / "frontend" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "PAPER2CODE_BACKEND_URL" in text


# ---------------------------------------------------------------------------
# .gitignore
# ---------------------------------------------------------------------------


def test_gitignore_contains_expected_entries():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for needle in (".venv", "__pycache__", ".pytest_cache", ".cache", "generated_projects", ".env"):
        assert needle in text, f".gitignore should contain {needle}"


def test_gitignore_ignores_release_audit_json():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "release_audit.json" in text, (
        ".gitignore should ignore release_audit.json so audit output is never committed"
    )


# ---------------------------------------------------------------------------
# Open-source release docs (Phase 10)
# ---------------------------------------------------------------------------


def test_release_checklist_mentions_audit_script():
    text = (REPO_ROOT / "RELEASE_CHECKLIST.md").read_text(encoding="utf-8")
    assert "release_audit" in text
    assert "RELEASE_AUDIT_REPORT.md" in text


def test_changelog_has_keep_a_changelog_format():
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Keep a Changelog" in text
    # At least one versioned section.
    assert re.search(r"^## \[\d+\.\d+\.\d+\]", text, re.MULTILINE), (
        "CHANGELOG.md should contain a `## [X.Y.Z]` section"
    )
    # The four canonical Keep-a-Changelog categories must be present
    # in the 0.1.0 entry (or `Unreleased`).
    for needle in ("Added", "Changed", "Fixed", "Security"):
        assert needle in text, f"CHANGELOG.md should mention '{needle}'"


def test_contributing_mentions_install_test_demo():
    text = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for needle in ("pip install", "pytest", "run_demo_case", "release_audit"):
        assert needle in text, f"CONTRIBUTING.md should mention '{needle}'"


def test_security_mentions_keys_and_runner_and_arxiv():
    text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY" in text
    assert "Claude Code" in text
    assert "arxiv.org" in text
    assert "HuggingFace" in text or "huggingface" in text.lower()


def test_license_is_mit_with_2026_copyright():
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Copyright (c) 2026" in text
    assert "Alex Walker" in text


def test_readme_has_release_audit_section():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Release Audit" in text or "## 🚦 Release Audit" in text, (
        "README.md should have a `## Release Audit` section linking the audit script"
    )
    assert "scripts/release_audit.py" in text
    assert "RELEASE_AUDIT_REPORT.md" in text


# ---------------------------------------------------------------------------
# No real API keys in repo
# ---------------------------------------------------------------------------


def test_no_anthropic_api_key_in_repo_text():
    """Walk text files; fail if any looks like a real key."""
    suspicious = re.compile(
        r"(sk-[A-Za-z0-9_\-]{20,}|ANTHROPIC_API_KEY\s*=\s*[A-Za-z0-9]{8,}|"
        r"sk-ant-[A-Za-z0-9_\-]{20,})"
    )
    skip_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".cache",
        "generated_projects",
        "node_modules",
    }
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if any(part in skip_dirs for part in rel.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        # Ignore test files that intentionally talk about key shapes.
        if "test_" in path.name:
            continue
        if suspicious.search(text):
            raise AssertionError(
                f"possible API key found in {rel}"
            )


# ---------------------------------------------------------------------------
# requirements.txt is sanity
# ---------------------------------------------------------------------------


def test_requirements_txt_minimum_entries():
    text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for needle in ("fastapi", "streamlit", "pydantic", "PyMuPDF", "torch", "pytest"):
        assert needle.lower() in text.lower(), f"requirements.txt missing {needle}"
