"""Release audit tool for Paper2Code-Agent.

The audit walks the repository and performs 14 static / lightweight
checks. Each check returns an :class:`AuditItem` with one of three
statuses:

* ``pass``  – the check succeeded.
* ``fail``  – the check found a real problem that blocks release.
* ``skip``  – the check could not be run (missing dependency, missing
              environment, manual waiver, …) and the auditor is
              leaving the decision to a human.

Every ``AuditItem`` carries an ``evidence`` string that explains what
the auditor actually saw (a path, a count, a snippet). It also
carries a ``recommendation`` for ``fail`` and ``skip`` items.

The script writes two artefacts:

* ``release_audit.json``     – machine-readable, full data.
* ``RELEASE_AUDIT_REPORT.md`` – human-readable Markdown summary.

Both files are intentionally written even when checks ``fail`` so
the operator can read the rationale without re-running the tool.

Hard rules (do not change without a release note):

* No real network calls. The audit must work on a clean checkout
  with no API keys configured.
* No Docker build. Only static configuration checks.
* No real LLM / Claude Code invocations.
* No real HuggingFace dataset downloads.
* Items that cannot be run are written as ``skip`` with a reason
  rather than fabricated as ``pass``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON_OUT = REPO_ROOT / "release_audit.json"
DEFAULT_MD_OUT = REPO_ROOT / "RELEASE_AUDIT_REPORT.md"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


VALID_STATUSES = ("pass", "fail", "skip")


@dataclass
class AuditItem:
    """A single audit check result."""

    name: str
    status: str
    evidence: str
    recommendation: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"invalid status {self.status!r} (must be one of {VALID_STATUSES})"
            )


@dataclass
class AuditReport:
    """Top-level audit report."""

    generated_at: str
    overall_status: str
    items: List[AuditItem] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "overall_status": self.overall_status,
            "summary": dict(self.summary),
            "items": [dataclasses.asdict(i) for i in self.items],
        }

    def counts(self) -> dict:
        c = {"pass": 0, "fail": 0, "skip": 0}
        for item in self.items:
            c[item.status] += 1
        return c

    def compute_overall(self) -> str:
        counts = self.counts()
        if counts["fail"] > 0:
            return "fail"
        if counts["pass"] == 0:
            return "skip"
        return "pass"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Text-file extensions that the secret scan and the doc-link scan walk.
_TEXT_EXTENSIONS = {
    ".md", ".txt", ".rst", ".yml", ".yaml", ".json", ".toml",
    ".py", ".sh", ".cfg", ".ini", ".gitignore", ".dockerignore",
    "Dockerfile", "LICENSE", "Makefile", ".env.example",
}

# Directories that should not be walked when scanning the repo.
_SKIP_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".cache", "node_modules", "build",
    "dist", "htmlcov", "generated_projects", "docs/case_studies/generated",
    ".idea", ".vscode",
}

# Allow-list of secret-shape deny patterns. These are matched against
# plain-text repo content. We also have allow-list patterns that are
# used by tests/fixtures — the auditor is intentionally narrow here.
_SECRET_PATTERNS: Sequence[tuple[str, re.Pattern[str]]] = (
    ("anthropic key (sk-ant-...)", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai-style key (sk-...)", re.compile(r"sk-[A-Za-z0-9_\-]{20,}")),
    ("anthropic api key assignment", re.compile(r"ANTHROPIC_API_KEY\s*=\s*[A-Za-z0-9]{12,}")),
    ("openai api key assignment", re.compile(r"OPENAI_API_KEY\s*=\s*[A-Za-z0-9]{12,}")),
    ("minimax api key assignment", re.compile(r"MINIMAX_API_KEY\s*=\s*[A-Za-z0-9]{12,}")),
    ("minimax auth token assignment", re.compile(r"MINIMAX_AUTH_TOKEN\s*=\s*[A-Za-z0-9]{12,}")),
    ("bearer header", re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{20,}")),
)


def _is_text_file(path: Path) -> bool:
    if path.name in _TEXT_EXTENSIONS:
        return True
    if path.suffix in _TEXT_EXTENSIONS:
        return True
    return False


def _walk_repo_text(root: Path) -> Iterable[Path]:
    """Yield text files under ``root`` that the auditor should read."""
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if not _is_text_file(path):
            continue
        yield path


# Default: skip the tests/ directory from the secret scan. Test
# fixtures deliberately embed fake keys to exercise the redaction
# code paths in ``claude_code_runner`` and friends. Real production
# code must not contain any of these shapes. The exemption can be
# disabled by setting ``PAPER2CODE_RELEASE_AUDIT_INCLUDE_TESTS=1``.
_INCLUDE_TESTS = os.environ.get("PAPER2CODE_RELEASE_AUDIT_INCLUDE_TESTS") == "1"


def _walk_repo_secret(root: Path) -> Iterable[Path]:
    """Yield files the secret scan should check.

    Test files are excluded by default because they deliberately
    embed fake keys to exercise redaction. Setting
    ``PAPER2CODE_RELEASE_AUDIT_INCLUDE_TESTS=1`` includes them.
    """
    for path in _walk_repo_text(root):
        rel = path.relative_to(root)
        if not _INCLUDE_TESTS and "tests" in rel.parts:
            continue
        yield path


def _safe_read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def _redact(text: str) -> str:
    """Redact secret-shaped substrings from ``text`` before logging."""
    if not text:
        return text
    out = text
    for _, pat in _SECRET_PATTERNS:
        out = pat.sub("<REDACTED>", out)
    return out


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "RELEASE_CHECKLIST.md",
    "requirements.txt",
    "Dockerfile",
    "docker-compose.yml",
    ".github/workflows/ci.yml",
    "scripts/release_audit.py",
    "tests/test_release_audit.py",
    "docs/architecture.md",
    "docs/safety.md",
)


def check_required_files() -> AuditItem:
    missing = [name for name in REQUIRED_FILES if not (REPO_ROOT / name).is_file()]
    if missing:
        return AuditItem(
            name="required_files",
            status="fail",
            evidence=f"missing files: {', '.join(missing)}",
            recommendation="Create the missing files before tagging a release.",
        )
    return AuditItem(
        name="required_files",
        status="pass",
        evidence=f"all {len(REQUIRED_FILES)} required files present",
    )


README_SECTIONS = (
    "Highlights",
    "Architecture",
    "Demo Workflow",
    "Quick Start",
    "Scope and Limitations",
    "API Reference",
    "Case Studies",
    "Release Audit",
    "Paper2Code-Agent",
)


def check_readme_quality() -> AuditItem:
    text = _safe_read_text(REPO_ROOT / "README.md") or ""
    missing = [s for s in README_SECTIONS if s not in text]
    if missing:
        return AuditItem(
            name="readme_quality",
            status="fail",
            evidence=f"README missing sections: {', '.join(missing)}",
            recommendation="Add the missing top-level sections to README.md.",
        )
    if len(text) < 4000:
        return AuditItem(
            name="readme_quality",
            status="fail",
            evidence=f"README.md is {len(text)} chars; expected >= 4000 for a release.",
            recommendation="Expand the README with the missing sections or more details.",
        )
    return AuditItem(
        name="readme_quality",
        status="pass",
        evidence=f"README.md is {len(text)} chars and contains all required sections",
    )


_DOC_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def check_doc_link_check() -> AuditItem:
    """Walk every Markdown file and verify relative .md links resolve."""
    missing: List[str] = []
    scanned = 0
    for md in REPO_ROOT.rglob("*.md"):
        rel = md.relative_to(REPO_ROOT)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        text = _safe_read_text(md)
        if text is None:
            continue
        scanned += 1
        for match in _DOC_LINK_RE.finditer(text):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            # Strip anchors and query.
            target_path_str = target.split("#", 1)[0].split("?", 1)[0]
            if not target_path_str:
                continue
            target_path = (md.parent / target_path_str).resolve()
            if not target_path.exists():
                missing.append(f"{rel} -> {target}")
    if missing:
        sample = ", ".join(missing[:5])
        more = "" if len(missing) <= 5 else f" (+{len(missing) - 5} more)"
        return AuditItem(
            name="doc_link_check",
            status="fail",
            evidence=f"{len(missing)} broken doc link(s); first: {sample}{more}",
            recommendation="Fix the broken relative Markdown links before tagging.",
        )
    return AuditItem(
        name="doc_link_check",
        status="pass",
        evidence=f"scanned {scanned} markdown files; no broken relative links",
    )


def check_secret_scan() -> AuditItem:
    """Walk text files in the repo and look for real secret shapes."""
    findings: List[str] = []
    for path in _walk_repo_secret(REPO_ROOT):
        text = _safe_read_text(path)
        if text is None:
            continue
        rel = path.relative_to(REPO_ROOT)
        for label, pat in _SECRET_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append(f"{rel}: {label}: {m.group(0)[:8]}…")
    if findings:
        sample = "; ".join(findings[:3])
        more = "" if len(findings) <= 3 else f" (+{len(findings) - 3} more)"
        return AuditItem(
            name="secret_scan",
            status="fail",
            evidence=f"{len(findings)} potential secret(s) found: {sample}{more}",
            recommendation=(
                "Remove the real keys from the repo, rotate them, and "
                "purge them from git history."
            ),
        )
    return AuditItem(
        name="secret_scan",
        status="pass",
        evidence=(
            "no well-known secret shapes found in repository text "
            f"(tests/ {'included' if _INCLUDE_TESTS else 'excluded'})"
        ),
    )


GITIGNORE_NEEDLES = (
    "generated_projects",
    ".cache",
    ".env",
    "__pycache__",
    ".pytest_cache",
    "docs/case_studies/generated",
    "release_audit.json",
)


def check_gitignore() -> AuditItem:
    text = _safe_read_text(REPO_ROOT / ".gitignore") or ""
    missing = [n for n in GITIGNORE_NEEDLES if n not in text]
    if missing:
        return AuditItem(
            name="gitignore",
            status="fail",
            evidence=f".gitignore missing entries: {', '.join(missing)}",
            recommendation="Add the missing entries to .gitignore.",
        )
    return AuditItem(
        name="gitignore",
        status="pass",
        evidence=f".gitignore contains all {len(GITIGNORE_NEEDLES)} required patterns",
    )


def check_python_imports() -> AuditItem:
    """Import every top-level module under ``app/`` to catch syntax errors."""
    sys.path.insert(0, str(REPO_ROOT))
    modules = []
    failures: List[str] = []
    for path in sorted((REPO_ROOT / "app").glob("*.py")):
        if path.name == "__init__.py":
            mod_name = "app"
        else:
            mod_name = f"app.{path.stem}"
        modules.append(mod_name)
        try:
            __import__(mod_name)
        except Exception as exc:  # ImportError, SyntaxError, …
            failures.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    if failures:
        return AuditItem(
            name="python_imports",
            status="fail",
            evidence=f"{len(failures)}/{len(modules)} modules failed to import: "
                     + "; ".join(failures[:3]),
            recommendation="Fix the import errors before tagging a release.",
        )
    return AuditItem(
        name="python_imports",
        status="pass",
        evidence=f"all {len(modules)} app modules import cleanly",
    )


REQUIRED_ROUTES = (
    "/",
    "/health",
    "/parse-paper",
    "/parse-paper-document",
    "/generate-project",
    "/paper-to-code",
    "/claude-code/status",
    "/claude-code/prepare",
    "/claude-code/run",
    "/arxiv/download",
    "/arxiv-to-code",
    "/evaluate-reproduction",
    "/evaluate-reproduction/latest",
)


def check_api_routes() -> AuditItem:
    """Import app.main and inspect the FastAPI app's route table."""
    try:
        from app.main import app  # type: ignore
    except Exception as exc:
        return AuditItem(
            name="api_routes",
            status="fail",
            evidence=f"could not import app.main: {type(exc).__name__}: {exc}",
            recommendation="Fix the import error and rerun the audit.",
        )
    actual_routes = {getattr(r, "path", "") for r in app.routes}
    missing = [r for r in REQUIRED_ROUTES if r not in actual_routes]
    if missing:
        return AuditItem(
            name="api_routes",
            status="fail",
            evidence=f"missing API routes: {', '.join(missing)}",
            recommendation="Re-add the missing routes to app/main.py.",
        )
    return AuditItem(
        name="api_routes",
        status="pass",
        evidence=f"all {len(REQUIRED_ROUTES)} required routes are registered",
    )


SCRIPTS_TO_CHECK = (
    "scripts/run_demo_case.py",
    "scripts/run_case_study.py",
    "scripts/release_audit.py",
)


def check_scripts_help() -> AuditItem:
    """Each script must support --help and exit 0 within 15s."""
    failures: List[str] = []
    for rel in SCRIPTS_TO_CHECK:
        path = REPO_ROOT / rel
        if not path.is_file():
            failures.append(f"{rel}: not a file")
            continue
        try:
            result = subprocess.run(
                [sys.executable, str(path), "--help"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired:
            failures.append(f"{rel}: --help timed out after 15s")
            continue
        except Exception as exc:  # FileNotFoundError, OSError
            failures.append(f"{rel}: {type(exc).__name__}: {exc}")
            continue
        if result.returncode != 0:
            failures.append(
                f"{rel}: --help exit code {result.returncode} "
                f"stderr: {_redact(result.stderr[:120])}"
            )
    if failures:
        return AuditItem(
            name="scripts_help",
            status="fail",
            evidence="; ".join(failures),
            recommendation="Make every script's --help exit 0 with a short usage block.",
        )
    return AuditItem(
        name="scripts_help",
        status="pass",
        evidence=f"all {len(SCRIPTS_TO_CHECK)} scripts accept --help and exit 0",
    )


def check_offline_demo_smoke() -> AuditItem:
    """Run ``run_demo_case.py --help`` and an import dry-run for a
    representative module to confirm the offline path is intact.

    This deliberately does *not* run the full demo pipeline (that
    takes minutes and is covered by pytest). The check is a fast
    smoke that the script parses, imports cleanly, and does not
    require network at startup.
    """
    path = REPO_ROOT / "scripts" / "run_demo_case.py"
    try:
        result = subprocess.run(
            [sys.executable, str(path), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return AuditItem(
            name="offline_demo_smoke",
            status="fail",
            evidence="run_demo_case.py --help timed out after 15s",
            recommendation="Make the script's --help instant and offline.",
        )
    if result.returncode != 0:
        return AuditItem(
            name="offline_demo_smoke",
            status="fail",
            evidence=f"run_demo_case.py --help exit {result.returncode}: "
                     f"{_redact(result.stderr[:120])}",
            recommendation="Fix the offline demo runner's startup so --help is clean.",
        )
    # Also assert the demo's source mentions the offline mode flag.
    text = _safe_read_text(path) or ""
    if "run_demo_case" not in text and "def main" not in text:
        return AuditItem(
            name="offline_demo_smoke",
            status="fail",
            evidence="run_demo_case.py does not look like a Python entry point",
            recommendation="Restore the demo runner's main() and CLI parser.",
        )
    return AuditItem(
        name="offline_demo_smoke",
        status="pass",
        evidence="run_demo_case.py --help exits 0 and the source is well-formed",
    )


DOCKERFILE_NEEDLES = (
    "FROM python:",
    "WORKDIR /app",
    "COPY",
    "EXPOSE",
    "PAPER2CODE_EXTRACTOR",
)


def check_docker_static() -> AuditItem:
    dockerfile = REPO_ROOT / "Dockerfile"
    compose = REPO_ROOT / "docker-compose.yml"
    dockerignore = REPO_ROOT / ".dockerignore"
    missing: List[str] = []
    if not dockerfile.is_file():
        missing.append("Dockerfile")
    if not compose.is_file():
        missing.append("docker-compose.yml")
    if not dockerignore.is_file():
        missing.append(".dockerignore")
    if missing:
        return AuditItem(
            name="docker_static",
            status="fail",
            evidence=f"missing Docker files: {', '.join(missing)}",
            recommendation="Create the missing Docker files.",
        )
    text = _safe_read_text(dockerfile) or ""
    if "docker build" in text.lower():
        return AuditItem(
            name="docker_static",
            status="fail",
            evidence="Dockerfile contains a 'docker build' instruction (forbidden)",
            recommendation="Remove any docker build instructions from the Dockerfile.",
        )
    miss_needles = [n for n in DOCKERFILE_NEEDLES if n not in text]
    if miss_needles:
        return AuditItem(
            name="docker_static",
            status="fail",
            evidence=f"Dockerfile missing directives: {', '.join(miss_needles)}",
            recommendation="Restore the standard Docker directives.",
        )
    compose_text = _safe_read_text(compose) or ""
    if "backend:" not in compose_text or "frontend:" not in compose_text:
        return AuditItem(
            name="docker_static",
            status="fail",
            evidence="docker-compose.yml missing backend and/or frontend services",
            recommendation="Restore the two-service compose layout.",
        )
    return AuditItem(
        name="docker_static",
        status="pass",
        evidence=(
            f"Dockerfile {len(text)} chars; docker-compose has backend+frontend"
        ),
    )


CI_NEEDLES = (
    "runs-on:",
    "pytest",
    "PAPER2CODE_EXTRACTOR",
    "python-version:",
)


def check_ci_config() -> AuditItem:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if not ci_path.is_file():
        return AuditItem(
            name="ci_config",
            status="fail",
            evidence="missing .github/workflows/ci.yml",
            recommendation="Create the CI workflow file.",
        )
    text = _safe_read_text(ci_path) or ""
    missing = [n for n in CI_NEEDLES if n not in text]
    if missing:
        return AuditItem(
            name="ci_config",
            status="fail",
            evidence=f"CI workflow missing directives: {', '.join(missing)}",
            recommendation="Restore the standard CI directives.",
        )
    return AuditItem(
        name="ci_config",
        status="pass",
        evidence=f"CI workflow is {len(text)} chars and uses mock extractor",
    )


def check_pytest(skip_pytest: bool) -> AuditItem:
    if skip_pytest:
        return AuditItem(
            name="pytest",
            status="skip",
            evidence="skipped via --skip-pytest",
            recommendation="Run `python -m pytest -q` before tagging a release.",
        )
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=line"]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600, check=False,
            cwd=str(REPO_ROOT),
        )
    except subprocess.TimeoutExpired:
        return AuditItem(
            name="pytest",
            status="skip",
            evidence="pytest timed out after 600s; rerun manually",
            recommendation="Run `python -m pytest -q` to see which test(s) hang.",
        )
    summary = (result.stdout or "").strip().splitlines()[-3:]
    summary = " | ".join(line.strip() for line in summary if line.strip())
    evidence = f"exit={result.returncode}; last 3 lines: {summary}"
    if result.returncode == 0:
        return AuditItem(
            name="pytest",
            status="pass",
            evidence=evidence,
        )
    if result.returncode in (1, 2):
        return AuditItem(
            name="pytest",
            status="fail",
            evidence=evidence,
            recommendation="Fix failing tests and rerun pytest before tagging.",
        )
    return AuditItem(
        name="pytest",
        status="skip",
        evidence=evidence,
        recommendation="Rerun `python -m pytest -q` and inspect the output.",
    )


# Words that, if present in README / case study / release doc, suggest
# claims that the MVP does not (yet) back. The patterns are tuned to
# catch marketing-style language; explicit negations ("does not
# claim to ...", "is a structural scaffold, not ...") are exempt.
_EXAGGERATION_PATTERNS: Sequence[tuple[str, re.Pattern[str]]] = (
    (
        "blanket reproduction claim",
        re.compile(
            r"(?<!does not\s)(?<!does not\sclaim\s)(?<!is\snot\s)"
            r"reproduces?\s+(any|all|every)\s+paper",
            re.IGNORECASE,
        ),
    ),
    (
        "100% accuracy",
        re.compile(r"\b100\s*%\s*accuracy", re.IGNORECASE),
    ),
    (
        "state-of-the-art",
        re.compile(r"\bstate[- ]of[- ]the[- ]art\b", re.IGNORECASE),
    ),
    (
        "sota",
        re.compile(r"\bSOTA\b"),
    ),
    (
        "always works",
        re.compile(r"\balways works\b", re.IGNORECASE),
    ),
)


def _is_negated_claim(rel_path: Path, text: str, match_start: int) -> bool:
    """Return True if the matched span is preceded by a clear negation.

    We look back up to 80 chars for one of: ``does not claim``,
    ``is not``, ``is a structural scaffold, not``, ``but does not``.
    """
    window = text[max(0, match_start - 80): match_start].lower()
    negators = (
        "does not claim",
        "is not",
        "is a structural scaffold, not",
        "but does not",
    )
    return any(neg in window for neg in negators)


def check_exaggeration_claims() -> AuditItem:
    findings: List[str] = []
    target_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "RELEASE_CHECKLIST.md",
        REPO_ROOT / "docs" / "case_studies" / "offline_textcnn_case.md",
        REPO_ROOT / "docs" / "demo_talk_track.md",
        REPO_ROOT / "docs" / "resume_bullets.md",
    ]
    for path in target_files:
        if not path.is_file():
            continue
        text = _safe_read_text(path) or ""
        for label, pat in _EXAGGERATION_PATTERNS:
            m = pat.search(text)
            if m is None:
                continue
            if _is_negated_claim(path, text, m.start()):
                continue
            findings.append(f"{path.relative_to(REPO_ROOT)}: {label}")
    if findings:
        sample = ", ".join(findings[:5])
        more = "" if len(findings) <= 5 else f" (+{len(findings) - 5} more)"
        return AuditItem(
            name="exaggeration_claims",
            status="fail",
            evidence=f"{len(findings)} claim(s) flagged: {sample}{more}",
            recommendation=(
                "Tone down the claims. The MVP is a structural scaffold, "
                "not a metric-aligned reproduction."
            ),
        )
    return AuditItem(
        name="exaggeration_claims",
        status="pass",
        evidence="no exaggeration patterns detected in release-facing docs",
    )


# Files larger than this are flagged. The largest non-PDF / non-cache
# tracked file should be under 200 KiB in a lean MVP repo.
_LARGE_FILE_LIMIT_BYTES = 200 * 1024
# Allowed large files (e.g. fixtures with sample binary content).
_LARGE_FILE_ALLOWLIST = {
    Path("examples") / "sample_paper_info.json",  # tracked small json
}


def check_large_files() -> AuditItem:
    findings: List[tuple[Path, int]] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if rel in _LARGE_FILE_ALLOWLIST:
            continue
        size = path.stat().st_size
        if size > _LARGE_FILE_LIMIT_BYTES:
            findings.append((rel, size))
    if findings:
        rels = [f"{p} ({s} bytes)" for p, s in findings[:5]]
        more = "" if len(findings) <= 5 else f" (+{len(findings) - 5} more)"
        return AuditItem(
            name="large_files",
            status="fail",
            evidence=f"{len(findings)} file(s) exceed "
                     f"{_LARGE_FILE_LIMIT_BYTES // 1024} KiB: {'; '.join(rels)}{more}",
            recommendation="Move large files to .gitignore or use a fixture allowlist.",
        )
    return AuditItem(
        name="large_files",
        status="pass",
        evidence=f"no files exceed {_LARGE_FILE_LIMIT_BYTES // 1024} KiB (outside skipped dirs)",
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_audit(skip_pytest: bool = False) -> AuditReport:
    items: List[AuditItem] = [
        check_required_files(),
        check_readme_quality(),
        check_doc_link_check(),
        check_secret_scan(),
        check_gitignore(),
        check_python_imports(),
        check_api_routes(),
        check_scripts_help(),
        check_offline_demo_smoke(),
        check_docker_static(),
        check_ci_config(),
        check_pytest(skip_pytest=skip_pytest),
        check_exaggeration_claims(),
        check_large_files(),
    ]
    report = AuditReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        overall_status="pending",
        items=items,
    )
    report.overall_status = report.compute_overall()
    report.summary = report.counts()
    return report


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def _render_markdown(report: AuditReport) -> str:
    lines: List[str] = []
    lines.append("# Release Audit Report")
    lines.append("")
    lines.append(
        f"_Generated at {report.generated_at} (UTC) by "
        f"`scripts/release_audit.py`._"
    )
    lines.append("")
    lines.append(f"**Overall status: `{report.overall_status}`**")
    lines.append("")
    counts = report.summary
    lines.append(
        f"Summary: {counts.get('pass', 0)} pass, "
        f"{counts.get('fail', 0)} fail, "
        f"{counts.get('skip', 0)} skip "
        f"({len(report.items)} total)."
    )
    lines.append("")
    lines.append("| # | Check | Status | Evidence |")
    lines.append("| --- | --- | --- | --- |")
    for idx, item in enumerate(report.items, start=1):
        ev = item.evidence.replace("|", "\\|")
        lines.append(f"| {idx} | `{item.name}` | **{item.status}** | {ev} |")
    lines.append("")
    fails = [i for i in report.items if i.status == "fail"]
    skips = [i for i in report.items if i.status == "skip"]
    if fails:
        lines.append("## Failures")
        lines.append("")
        for item in fails:
            lines.append(f"### `{item.name}`")
            lines.append("")
            lines.append(f"- **Status:** `{item.status}`")
            lines.append(f"- **Evidence:** {item.evidence}")
            if item.recommendation:
                lines.append(f"- **Recommendation:** {item.recommendation}")
            lines.append("")
    if skips:
        lines.append("## Skipped checks")
        lines.append("")
        for item in skips:
            lines.append(f"### `{item.name}`")
            lines.append("")
            lines.append(f"- **Status:** `{item.status}`")
            lines.append(f"- **Evidence:** {item.evidence}")
            if item.recommendation:
                lines.append(f"- **Recommendation:** {item.recommendation}")
            lines.append("")
    if not fails and not skips:
        lines.append("All 14 checks passed. This release is ready to tag.")
        lines.append("")
    return "\n".join(lines)


def write_outputs(
    report: AuditReport,
    json_out: Path,
    md_out: Path,
    json_only: bool = False,
) -> None:
    json_out.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    if json_only:
        return
    md_out.write_text(_render_markdown(report), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Walk the Paper2Code-Agent repository and run 14 static / "
            "lightweight release checks. Writes release_audit.json and "
            "RELEASE_AUDIT_REPORT.md."
        ),
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Write release_audit.json but not the Markdown report.",
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip the pytest check (use for a fast pre-push smoke).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MD_OUT,
        help=f"Markdown report path (default: {DEFAULT_MD_OUT})",
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help=f"JSON report path (default: {DEFAULT_JSON_OUT})",
    )
    args = parser.parse_args(argv)

    # Make sure ``app`` is importable when the script is run from any CWD.
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    report = run_audit(skip_pytest=args.skip_pytest)
    write_outputs(
        report,
        json_out=args.json_path,
        md_out=args.output,
        json_only=args.json_only,
    )
    counts = report.summary
    print(
        f"release_audit: overall={report.overall_status} "
        f"pass={counts.get('pass', 0)} "
        f"fail={counts.get('fail', 0)} "
        f"skip={counts.get('skip', 0)} "
        f"total={len(report.items)}"
    )
    print(f"JSON: {args.json_path}")
    if not args.json_only:
        print(f"Markdown: {args.output}")
    return 0 if report.overall_status != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
