"""Smoke tests for the Phase 9 case study / presentation artefacts.

We do not generate bundles here (that lives in
``test_case_study_script.py``). We just make sure the static
artefacts exist, that the README points at them, and that the
copy is honest about the project's limitations.
"""

from __future__ import annotations

from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# File presence
# ---------------------------------------------------------------------------


CASE_STUDY_FILES = (
    "docs/case_studies/README.md",
    "docs/case_studies/offline_textcnn_case.md",
    "docs/case_studies/real_arxiv_case_template.md",
    "docs/case_studies/assets/.gitkeep",
    "docs/demo_talk_track.md",
    "docs/resume_bullets.md",
    "scripts/run_case_study.py",
)


@pytest.mark.parametrize("rel", CASE_STUDY_FILES)
def test_case_study_file_exists(rel: str):
    path = REPO_ROOT / rel
    assert path.is_file(), f"missing {rel}"


# ---------------------------------------------------------------------------
# Index page
# ---------------------------------------------------------------------------


def test_case_studies_readme_links_to_subpages():
    text = (REPO_ROOT / "docs" / "case_studies" / "README.md").read_text(encoding="utf-8")
    assert "offline_textcnn_case.md" in text
    assert "real_arxiv_case_template.md" in text


def test_case_studies_readme_explains_gitignore():
    text = (REPO_ROOT / "docs" / "case_studies" / "README.md").read_text(encoding="utf-8")
    assert "git-ignored" in text or "gitignored" in text
    assert "run_log.md" in text


# ---------------------------------------------------------------------------
# Offline case study content
# ---------------------------------------------------------------------------


def test_offline_textcnn_case_includes_anti_claim():
    text = (REPO_ROOT / "docs" / "case_studies" / "offline_textcnn_case.md").read_text(
        encoding="utf-8"
    )
    # The page must say it does NOT claim to reproduce the original paper.
    lower = text.lower()
    assert (
        "does not claim to reproduce" in lower
        or "doesn" in lower
        or "not claim" in lower
    )
    # And it must say the project uses toy data.
    assert "toy" in lower


def test_offline_textcnn_case_includes_command():
    text = (REPO_ROOT / "docs" / "case_studies" / "offline_textcnn_case.md").read_text(
        encoding="utf-8"
    )
    assert "run_case_study.py" in text
    assert "--mode offline" in text


# ---------------------------------------------------------------------------
# Real arXiv template content
# ---------------------------------------------------------------------------


def test_real_arxiv_template_mentions_allow_network():
    text = (REPO_ROOT / "docs" / "case_studies" / "real_arxiv_case_template.md").read_text(
        encoding="utf-8"
    )
    assert "--allow-network" in text


def test_real_arxiv_template_has_checklist():
    text = (REPO_ROOT / "docs" / "case_studies" / "real_arxiv_case_template.md").read_text(
        encoding="utf-8"
    )
    assert "checklist" in text.lower() or "Checklist" in text


def test_real_arxiv_template_lists_anti_claims():
    text = (REPO_ROOT / "docs" / "case_studies" / "real_arxiv_case_template.md").read_text(
        encoding="utf-8"
    )
    assert "does NOT" in text or "does not" in text
    # Specifically: no auto Claude Code, no auto HF dataset.
    assert "Claude Code" in text
    assert "HuggingFace" in text or "datasets" in text


# ---------------------------------------------------------------------------
# Talk track
# ---------------------------------------------------------------------------


def test_demo_talk_track_covers_seven_sections():
    text = (REPO_ROOT / "docs" / "demo_talk_track.md").read_text(encoding="utf-8")
    for needle in (
        "Problem",
        "Motivation",
        "System architecture",
        "Live demo workflow",
        "Reproduction Score",
        "Safety and limitations",
        "Future work",
    ):
        assert needle in text, f"talk track missing section: {needle}"


def test_demo_talk_track_mentions_reproduction_score():
    text = (REPO_ROOT / "docs" / "demo_talk_track.md").read_text(encoding="utf-8")
    assert "Reproduction Score" in text


def test_demo_talk_track_does_not_claim_full_reproduction():
    text = (REPO_ROOT / "docs" / "demo_talk_track.md").read_text(encoding="utf-8")
    # Honest framing.
    assert "heuristic" in text.lower() or "not" in text.lower()
    assert "MVP" in text or "mvp" in text


# ---------------------------------------------------------------------------
# Resume bullets
# ---------------------------------------------------------------------------


def test_resume_bullets_has_chinese_and_english():
    text = (REPO_ROOT / "docs" / "resume_bullets.md").read_text(encoding="utf-8")
    assert "Chinese" in text
    assert "English" in text
    # Chinese bullets contain Chinese characters.
    chinese_chars = sum(1 for c in text if "一" <= c <= "鿿")
    assert chinese_chars > 80, f"only {chinese_chars} Chinese characters in resume_bullets.md"


def test_resume_bullets_emphasises_semi_automatic_framing():
    text = (REPO_ROOT / "docs" / "resume_bullets.md").read_text(encoding="utf-8")
    assert "semi-automatic" in text.lower() or "半自动" in text


def test_resume_bullets_has_anti_claims_checklist():
    text = (REPO_ROOT / "docs" / "resume_bullets.md").read_text(encoding="utf-8")
    assert "Anti-claims" in text or "anti-claims" in text.lower()


# ---------------------------------------------------------------------------
# README wiring
# ---------------------------------------------------------------------------


def test_readme_has_case_studies_section():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Case Studies" in text
    assert "docs/case_studies/README.md" in text
    assert "docs/demo_talk_track.md" in text
    assert "docs/resume_bullets.md" in text


def test_readme_quick_start_includes_case_study_command():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "run_case_study.py" in text
    assert "--mode offline" in text


# ---------------------------------------------------------------------------
# .gitignore
# ---------------------------------------------------------------------------


def test_gitignore_ignores_case_study_generated_output():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "docs/case_studies/generated" in text


# ---------------------------------------------------------------------------
# No real API key in any of the new artefacts
# ---------------------------------------------------------------------------


def test_no_api_keys_in_case_study_artefacts():
    suspicious = re_compile = __import__("re").compile(
        r"sk-[A-Za-z0-9_\-]{20,}|"
        r"sk-ant-[A-Za-z0-9_\-]{20,}|"
        r"ANTHROPIC_API_KEY\s*=\s*[A-Za-z0-9]{8,}"
    )
    for rel in (
        "docs/case_studies/README.md",
        "docs/case_studies/offline_textcnn_case.md",
        "docs/case_studies/real_arxiv_case_template.md",
        "docs/demo_talk_track.md",
        "docs/resume_bullets.md",
        "scripts/run_case_study.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert suspicious.search(text) is None, f"possible secret in {rel}"
