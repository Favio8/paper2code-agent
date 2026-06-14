"""Smoke tests for ``PROJECT_OVERVIEW.md``.

PROJECT_OVERVIEW is a hand-edited one-pager that must stay aligned
with the real repository state — exact test count, the right
arXiv ids, the right disclaimers, no exaggeration. These tests
pin the contract so a careless edit cannot drift the overview
back to over-claiming.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent

OVERVIEW = REPO_ROOT / "PROJECT_OVERVIEW.md"
MAIN_README = REPO_ROOT / "README.md"


# ---------------------------------------------------------------------------
# File presence
# ---------------------------------------------------------------------------


def test_overview_exists():
    assert OVERVIEW.is_file(), f"missing {OVERVIEW}"


@pytest.fixture(scope="module")
def overview_text() -> str:
    assert OVERVIEW.is_file(), f"missing {OVERVIEW}"
    return OVERVIEW.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Content checks
# ---------------------------------------------------------------------------


def test_overview_mentions_paper2code_agent(overview_text: str):
    assert "Paper2Code-Agent" in overview_text


def test_overview_explains_heuristic_score(overview_text: str):
    """The overview must call out that the Reproduction Score is
    a heuristic, not a faithful paper reproduction.
    """
    norm = re.sub(r"\s+", " ", overview_text.lower())
    assert "heuristic" in norm, (
        "PROJECT_OVERVIEW.md must explain that the Reproduction Score is heuristic"
    )


def test_overview_scopes_to_nlp_text_classification(overview_text: str):
    norm = re.sub(r"\s+", " ", overview_text.lower())
    assert "nlp text classification" in norm, (
        "PROJECT_OVERVIEW.md must scope the MVP to NLP text classification"
    )


def test_overview_cites_1408_5882(overview_text: str):
    assert "1408.5882" in overview_text


def test_overview_cites_1706_03762(overview_text: str):
    assert "1706.03762" in overview_text


def test_overview_mentions_claude_code_runner(overview_text: str):
    norm = re.sub(r"\s+", " ", overview_text.lower())
    assert "claude code runner" in norm, (
        "PROJECT_OVERVIEW.md must keep the 'Claude Code Runner' module name"
    )


def test_overview_does_not_claim_full_reproduction(overview_text: str):
    """Belt-and-suspenders: the overview must not say anything as
    strong as ``fully reproduce any paper``. We don't pin the
    exact phrasing, just forbid the worst overclaim.
    """
    forbidden_phrases = [
        "fully reproduce any paper",
        "guarantee reproduction",
        "guaranteed reproduction",
        "100% accurate reproduction",
        "perfect reproduction",
    ]
    norm = overview_text.lower()
    for phrase in forbidden_phrases:
        assert phrase not in norm, (
            f"PROJECT_OVERVIEW.md must not contain the overclaim {phrase!r}"
        )


# ---------------------------------------------------------------------------
# Cross-references
# ---------------------------------------------------------------------------


def test_readme_links_to_overview():
    assert MAIN_README.is_file()
    body = MAIN_README.read_text(encoding="utf-8")
    assert "PROJECT_OVERVIEW.md" in body, (
        "README.md must link to PROJECT_OVERVIEW.md"
    )


# ---------------------------------------------------------------------------
# Numbers must match the real repository state
# ---------------------------------------------------------------------------


def test_overview_test_count_matches_actual_pytest(overview_text: str):
    """The overview pins the pytest count to a real number. We do
    not pin the exact value (it changes as tests are added), but
    we do require it to be present as a ``NNN passed`` substring
    — and we do a sanity check that the number is at least the
    count we shipped with (350+).
    """
    m = re.search(r"(\d+)\s+passed", overview_text)
    assert m, (
        "PROJECT_OVERVIEW.md must contain a `NNN passed` pytest summary line"
    )
    n = int(m.group(1))
    assert n >= 350, (
        f"PROJECT_OVERVIEW.md claims only {n} passed tests; that "
        "is below the minimum we ship with"
    )


def test_overview_release_audit_numbers_match_actual(overview_text: str):
    """The release audit must be quoted as a ``pass / fail / skip``
    line; the exact numbers will move as checks are added, but the
    document must not contradict the auditor's vocabulary.
    """
    norm = overview_text.lower()
    for keyword in ("pass", "fail", "skip"):
        assert keyword in norm, (
            f"PROJECT_OVERVIEW.md must mention release audit keyword {keyword!r}"
        )
    # Must mention the auditor script by name.
    assert "scripts/release_audit.py" in overview_text
    # And must show actual audit numbers with at least 3-digit-style
    # slash-counts like "13 pass / 0 fail / 1 skip" or similar. We
    # just look for a pattern with `N pass / N fail / N skip` and
    # the match must be there at least twice (--skip-pytest and
    # full).
    pattern = re.compile(r"\d+\s+pass\s*/\s*0\s+fail\s*/\s*\d+\s+skip")
    matches = pattern.findall(overview_text)
    assert len(matches) >= 2, (
        "PROJECT_OVERVIEW.md must list both `release_audit --skip-pytest` "
        "and the full `release_audit` numbers as `N pass / 0 fail / N skip`"
    )


def test_overview_does_not_promise_bleu_reproduction(overview_text: str):
    """The overview must not promise a faithful BLEU / WMT / accuracy
    reproduction. This is the worst class of overclaim for an
    arXiv demo.
    """
    norm = overview_text.lower()
    forbidden = [
        "reproduces the paper's bleu",
        "reproduces the paper's accuracy",
        "reproduces the paper's metrics",
        "reproduces the original paper's metrics",
    ]
    for phrase in forbidden:
        assert phrase not in norm, (
            f"PROJECT_OVERVIEW.md must not claim {phrase!r}"
        )
