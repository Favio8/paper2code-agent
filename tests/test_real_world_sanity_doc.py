"""Smoke tests for ``docs/case_studies/real_world_sanity_checks.md``.

The doc is a hand-edited artefact that must keep citing the right
arXiv ids, the right detected model names, and the right scope
caveats. These tests pin the contract so a careless edit cannot
silently drop a citation or soften the disclaimer.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent

DOC_PATH = REPO_ROOT / "docs" / "case_studies" / "real_world_sanity_checks.md"
CASES_README = REPO_ROOT / "docs" / "case_studies" / "README.md"
MAIN_README = REPO_ROOT / "README.md"
GITIGNORE = REPO_ROOT / ".gitignore"


# ---------------------------------------------------------------------------
# File presence
# ---------------------------------------------------------------------------


def test_real_world_sanity_checks_doc_exists():
    assert DOC_PATH.is_file(), (
        f"missing {DOC_PATH}. This doc is the cite-able summary of "
        "the two real arXiv runs that ship with v0.1.0."
    )


# ---------------------------------------------------------------------------
# Content checks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def doc_text() -> str:
    assert DOC_PATH.is_file(), f"missing {DOC_PATH}"
    return DOC_PATH.read_text(encoding="utf-8")


def test_doc_mentions_1408_5882(doc_text: str):
    assert "1408.5882" in doc_text, (
        "real_world_sanity_checks.md must cite arXiv 1408.5882 (Kim 2014 TextCNN)"
    )


def test_doc_mentions_1706_03762(doc_text: str):
    assert "1706.03762" in doc_text, (
        "real_world_sanity_checks.md must cite arXiv 1706.03762 (Vaswani 2017 Transformer)"
    )


def test_doc_mentions_textcnn(doc_text: str):
    assert "TextCNN" in doc_text, (
        "real_world_sanity_checks.md must record TextCNN as the detected model for 1408.5882"
    )


def test_doc_mentions_transformer(doc_text: str):
    assert "Transformer" in doc_text, (
        "real_world_sanity_checks.md must record Transformer as the detected model for 1706.03762"
    )


def test_doc_explains_heuristic_score(doc_text: str):
    """The doc must call out that the score is heuristic, not a
    real metric reproduction. (Case-insensitive, because the doc
    spells it both as 'heuristic' and 'heuristic Reproduction
    Score'.)
    """
    assert "heuristic" in doc_text.lower(), (
        "real_world_sanity_checks.md must explain that the Reproduction Score is heuristic"
    )


def test_doc_has_out_of_scope_disclaimer(doc_text: str):
    """The Vaswani 2017 entry must say it is outside the
    text-classification MVP scope. (Case-insensitive so we don't
    pin the exact capitalisation; whitespace-tolerant because the
    phrase wraps across a line in the doc.)
    """
    norm = re.sub(r"\s+", " ", doc_text.lower())
    assert "outside current text-classification mvp scope" in norm, (
        "real_world_sanity_checks.md must call out that the Transformer "
        "run is outside the text-classification MVP scope"
    )


def test_doc_mentions_score_grade_for_1408(doc_text: str):
    """The Kim 2014 score / grade is what makes the case study
    cite-able. 0.86 / A.
    """
    assert "0.86" in doc_text and "A" in doc_text


def test_doc_mentions_score_grade_for_1706(doc_text: str):
    """The Vaswani 2017 score / grade is the honest out-of-scope
    answer. 0.82 / B.
    """
    assert "0.82" in doc_text and "B" in doc_text


def test_doc_warns_about_default_toy_dataset(doc_text: str):
    """The doc must spell out that real datasets are not
    downloaded — otherwise readers could mistake the heuristic
    score for a faithful reproduction.
    """
    assert "toy" in doc_text.lower() and (
        "real dataset" in doc_text.lower()
        or "real datasets" in doc_text.lower()
    )


def test_doc_warns_about_claude_code_being_opt_in(doc_text: str):
    """The doc must say Claude Code is not auto-invoked.
    """
    assert "claude code" in doc_text.lower() and "auto" in doc_text.lower()


def test_doc_does_not_commit_generated_outputs_to_git(doc_text: str):
    """The doc must explain that the full bundles under
    ``docs/case_studies/generated/`` are git-ignored.
    """
    assert "git-ignored" in doc_text.lower() or "gitignored" in doc_text.lower()


# ---------------------------------------------------------------------------
# Cross-references from the rest of the docs tree
# ---------------------------------------------------------------------------


def test_cases_readme_links_to_real_world_sanity_checks():
    assert CASES_README.is_file()
    body = CASES_README.read_text(encoding="utf-8")
    assert "real_world_sanity_checks.md" in body, (
        "docs/case_studies/README.md must link to real_world_sanity_checks.md"
    )


def test_main_readme_links_to_real_world_sanity_checks():
    assert MAIN_README.is_file()
    body = MAIN_README.read_text(encoding="utf-8")
    assert "real_world_sanity_checks.md" in body, (
        "README.md must link to docs/case_studies/real_world_sanity_checks.md"
    )


# ---------------------------------------------------------------------------
# .gitignore must still ignore generated bundles (and keep .gitkeep)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gitignore_text() -> str:
    assert GITIGNORE.is_file()
    return GITIGNORE.read_text(encoding="utf-8")


def test_gitignore_ignores_generated_bundles(gitignore_text: str):
    # The line may be either `docs/case_studies/generated/*` or
    # `docs/case_studies/generated/*` (trailing slash / no
    # trailing slash). Just look for the prefix.
    pattern = re.compile(
        r"^\s*docs/case_studies/generated/\*",
        re.MULTILINE,
    )
    assert pattern.search(gitignore_text), (
        ".gitignore must ignore docs/case_studies/generated/* "
        "so generated case study bundles are not committed"
    )


def test_gitignore_keeps_gitkeep_in_generated(gitignore_text: str):
    """`!docs/case_studies/generated/.gitkeep` must remain so the
    directory itself stays in git.
    """
    assert "!docs/case_studies/generated/.gitkeep" in gitignore_text, (
        ".gitignore must keep docs/case_studies/generated/.gitkeep"
    )


def test_gitignore_keeps_generated_projects_gitkeep(gitignore_text: str):
    """Defense in depth: generated_projects/.gitkeep must also
    still be kept.
    """
    assert "!generated_projects/.gitkeep" in gitignore_text, (
        ".gitignore must keep generated_projects/.gitkeep"
    )


def test_real_world_sanity_doc_is_under_case_studies_but_not_in_generated():
    """The doc itself must live under docs/case_studies/, not under
    docs/case_studies/generated/ — otherwise it would be ignored.
    """
    rel = DOC_PATH.relative_to(REPO_ROOT).as_posix()
    assert rel.startswith("docs/case_studies/")
    assert "generated/" not in rel
