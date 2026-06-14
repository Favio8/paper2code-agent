"""Real-paper-style case study runner for Paper2Code-Agent.

The previous ``scripts/run_demo_case.py`` covers a one-shot offline
demo. This script is the *case study* runner: it produces a small
bundle of artefacts (PaperInfo, plan, report, reproduction score,
machine-readable summary, run log) under
``docs/case_studies/generated/`` so the same run can be cited in a
talk, a resume, or a screencast.

Modes
-----

* ``offline`` (default)
    Uses ``examples/sample_paper_info.json`` as input. **No network,
    no LLM, no Claude Code, no HuggingFace download.**

* ``arxiv``
    Uses ``arxiv_fetcher`` to download a PDF and run the full
    Paper2Code pipeline on it. **Opt-in only**: must be explicitly
    passed via ``--allow-network``. Default extractor is still
    ``mock``; Claude Code runner is not auto-invoked.

Usage
-----

::

    # offline (default; no network)
    python scripts/run_case_study.py --mode offline --force

    # real arXiv case (opt-in network)
    python scripts/run_case_study.py --mode arxiv \\
        --arxiv-id 1408.5882 --allow-network --force
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE = REPO_ROOT / "examples" / "sample_paper_info.json"
DEFAULT_OUTPUT_BASE = REPO_ROOT / "generated_projects"
DEFAULT_CASE_BASE = REPO_ROOT / "docs" / "case_studies" / "generated"

# Make ``app`` importable when this script is launched from any CWD.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Patterns that look like secrets. We strip them from anything that
# ends up in ``run_log.md`` so a stray env var or a stdout leak does
# not get persisted next to the case study.
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"ANTHROPIC_API_KEY\s*=\s*[^\s\"']+", re.IGNORECASE),
    re.compile(r"OPENAI_API_KEY\s*=\s*[^\s\"']+", re.IGNORECASE),
    re.compile(r"MINIMAX_API_KEY\s*=\s*[^\s\"']+", re.IGNORECASE),
    re.compile(r"MINIMAX_AUTH_TOKEN\s*=\s*[^\s\"']+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{10,}", re.IGNORECASE),
]


def _redact(text: str) -> str:
    if not text:
        return text
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class StepResult:
    name: str
    ok: bool
    returncode: int
    duration_seconds: float
    message: str = ""
    artifacts: List[str] = field(default_factory=list)


@dataclass
class CaseStudyResult:
    mode: str
    paper_source: str
    project_dir: str
    output_dir: str
    score: Optional[float] = None
    grade: Optional[str] = None
    files: List[str] = field(default_factory=list)
    run_log_path: Optional[str] = None
    case_summary_path: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    success: bool = False
    message: str = ""
    steps: List[StepResult] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    command: str = ""

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "paper_source": self.paper_source,
            "project_dir": self.project_dir,
            "output_dir": self.output_dir,
            "score": self.score,
            "grade": self.grade,
            "files": list(self.files),
            "run_log_path": self.run_log_path,
            "case_summary_path": self.case_summary_path,
            "warnings": list(self.warnings),
            "success": self.success,
            "message": self.message,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "command": self.command,
            "steps": [
                {
                    "name": s.name,
                    "ok": s.ok,
                    "returncode": s.returncode,
                    "duration_seconds": round(s.duration_seconds, 3),
                    "message": _redact(s.message) if s.message else "",
                    "artifacts": list(s.artifacts),
                }
                for s in self.steps
            ],
        }


# ---------------------------------------------------------------------------
# Subprocess helper
# ---------------------------------------------------------------------------


def _run(
    name: str,
    command: List[str],
    cwd: Path,
    timeout_seconds: int,
) -> StepResult:
    start = time.time()
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout_seconds)),
            shell=False,
            check=False,
        )
        duration = time.time() - start
        ok = completed.returncode == 0
        msg = ((completed.stderr or completed.stdout or "").strip().splitlines() or [""])[-1]
        return StepResult(
            name=name,
            ok=ok,
            returncode=int(completed.returncode),
            duration_seconds=duration,
            message=_redact(msg[:400]),
        )
    except subprocess.TimeoutExpired:
        return StepResult(
            name=name,
            ok=False,
            returncode=-1,
            duration_seconds=time.time() - start,
            message=f"timeout after {timeout_seconds}s",
        )
    except FileNotFoundError as exc:
        return StepResult(
            name=name,
            ok=False,
            returncode=-2,
            duration_seconds=time.time() - start,
            message=f"binary not found: {exc}",
        )
    except Exception as exc:  # pragma: no cover - defensive
        return StepResult(
            name=name,
            ok=False,
            returncode=-3,
            duration_seconds=time.time() - start,
            message=f"subprocess error: {exc}",
        )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _generate_project(
    paper,
    project_dir: Path,
    force: bool,
) -> tuple[Path, str]:
    """Generate a PyTorch project at ``project_dir``.

    Returns ``(project_dir, paper_dump_json)``.
    """
    from app.code_generator import generate_pytorch_project
    from app.report_generator import write_reproduction_report

    if force and project_dir.exists():
        shutil.rmtree(project_dir, ignore_errors=True)
    project_dir.parent.mkdir(parents=True, exist_ok=True)
    project = generate_pytorch_project(paper, output_root=str(project_dir.parent))
    generated = Path(project.output_dir)
    if generated.resolve() != project_dir.resolve():
        if project_dir.exists():
            shutil.rmtree(project_dir, ignore_errors=True)
        shutil.move(str(generated), str(project_dir))
        project = project.model_copy(update={"output_dir": str(project_dir)})

    # Reproduction report.
    report_path = project_dir / "reproduction_report.md"
    write_reproduction_report(paper, project, path=str(report_path))

    # PaperInfo as a standalone file.
    (project_dir / "paper_info.json").write_text(
        paper.model_dump_json(indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return project_dir, paper.model_dump_json(indent=2, ensure_ascii=False)


def _copy_artifacts_to_case(
    project_dir: Path,
    output_dir: Path,
) -> List[str]:
    """Copy the relevant artefacts from ``project_dir`` into
    ``output_dir``. Returns the list of files written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    files: List[str] = []
    candidates = [
        "paper_info.json",
        "reproduction_plan.md",
        "reproduction_report.md",
        "reproduction_score.json",
        "reproduction_score.md",
    ]
    for rel in candidates:
        src = project_dir / rel
        if src.is_file():
            dst = output_dir / rel
            dst.write_bytes(src.read_bytes())
            files.append(str(dst))
    return files


def _write_run_log(
    log_path: Path,
    *,
    mode: str,
    paper_source: str,
    project_dir: Path,
    output_dir: Path,
    command_str: str,
    started_at: str,
    finished_at: str,
    steps: List[StepResult],
    warnings: List[str],
    score: Optional[float],
    grade: Optional[str],
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# Case Study Run Log\n\n")
    lines.append(f"- mode: `{mode}`\n")
    lines.append(f"- paper_source: `{paper_source}`\n")
    lines.append(f"- started_at: `{started_at}`\n")
    lines.append(f"- finished_at: `{finished_at}`\n")
    lines.append(f"- command: `{command_str}`\n")
    lines.append(f"- project_dir: `{project_dir}`\n")
    lines.append(f"- case_output_dir: `{output_dir}`\n")
    if score is not None and grade is not None:
        lines.append(f"- reproduction_score: `{score:.3f}` (grade `{grade}`)\n")
    lines.append("\n## Commands executed\n\n")
    lines.append("| Step | Return code | Duration (s) | Note |\n")
    lines.append("| --- | ---: | ---: | --- |\n")
    for s in steps:
        lines.append(
            f"| `{s.name}` | {s.returncode} | {s.duration_seconds:.2f} | "
            f"{_redact(s.message)[:200].replace(chr(10), ' ')} |\n"
        )
    lines.append("\n## Per-step output (truncated)\n\n")
    for s in steps:
        lines.append(f"### `{s.name}`\n\n")
        lines.append(f"```text\n{_redact(s.message)[:1000]}\n```\n\n")
    if warnings:
        lines.append("## Warnings\n\n")
        for w in warnings:
            lines.append(f"- {w}\n")
        lines.append("\n")
    lines.append("## Next steps\n\n")
    lines.append(
        "- Open `reproduction_score.md` for the per-dimension evidence and "
        "recommendations.\n"
    )
    lines.append(
        "- Open `reproduction_report.md` for the parser evidence and the "
        "reproduction score section.\n"
    )
    if mode == "offline":
        lines.append(
            "- To run on a real paper, re-run with `--mode arxiv "
            "--arxiv-id <id> --allow-network`.\n"
        )
    else:
        lines.append(
            "- The generated project uses the toy dataset by default. To "
            "switch to a real benchmark, edit `configs/default.yaml` and "
            "run `pip install datasets`.\n"
        )
    log_path.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Mode: offline
# ---------------------------------------------------------------------------


def _run_offline(
    *,
    sample_paper_info_path: Path,
    project_dir: Path,
    output_dir: Path,
    force: bool,
    timeout_seconds: int,
    command_str: str,
) -> CaseStudyResult:
    from app.schemas import PaperInfo

    started = datetime.now(timezone.utc).isoformat()
    steps: List[StepResult] = []
    warnings: List[str] = []

    if not sample_paper_info_path.is_file():
        return CaseStudyResult(
            mode="offline",
            paper_source=str(sample_paper_info_path),
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"sample paper info not found: {sample_paper_info_path}",
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )

    if project_dir.exists() and not force:
        return CaseStudyResult(
            mode="offline",
            paper_source=str(sample_paper_info_path),
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=(
                f"project_dir already exists: {project_dir}. "
                "Re-run with --force to overwrite."
            ),
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )

    # ---- Step A: parse sample
    t0 = time.time()
    try:
        paper = PaperInfo.model_validate_json(
            sample_paper_info_path.read_text(encoding="utf-8")
        )
        steps.append(
            StepResult(
                name="parse_sample",
                ok=True,
                returncode=0,
                duration_seconds=time.time() - t0,
                message=f"parsed {paper.title}",
            )
        )
    except Exception as exc:
        return CaseStudyResult(
            mode="offline",
            paper_source=str(sample_paper_info_path),
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"failed to parse sample_paper_info.json: {exc}",
            steps=steps,
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )

    # ---- Step B: generate
    t0 = time.time()
    try:
        project_dir, _ = _generate_project(paper, project_dir, force=force)
        steps.append(
            StepResult(
                name="generate_project",
                ok=True,
                returncode=0,
                duration_seconds=time.time() - t0,
                message=f"project at {project_dir}",
            )
        )
    except Exception as exc:
        return CaseStudyResult(
            mode="offline",
            paper_source=str(sample_paper_info_path),
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"generate_pytorch_project failed: {exc}",
            steps=steps,
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )

    # ---- Step C: smoke test
    smoke = _run(
        "smoke_test",
        [sys.executable, "-m", "pytest", "tests/test_smoke.py", "-q"],
        cwd=project_dir,
        timeout_seconds=timeout_seconds,
    )
    steps.append(smoke)

    # ---- Step D: train
    train = _run(
        "train",
        [sys.executable, "-m", "src.train", "--config", "configs/default.yaml"],
        cwd=project_dir,
        timeout_seconds=timeout_seconds,
    )
    steps.append(train)

    # ---- Step E: evaluate
    eval_step = _run(
        "evaluate",
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "--config",
            "configs/default.yaml",
            "--checkpoint",
            "checkpoints/model.pt",
        ],
        cwd=project_dir,
        timeout_seconds=timeout_seconds,
    )
    steps.append(eval_step)

    # ---- Step F: reproduction score (no nested pytest / train)
    score_val: Optional[float] = None
    grade_val: Optional[str] = None
    try:
        from app.reproduction_evaluator import evaluate_reproduction_project

        score = evaluate_reproduction_project(
            project_dir=str(project_dir),
            run_tests=False,
            run_train=False,
            run_evaluate=False,
            timeout_seconds=timeout_seconds,
        )
        score_val = float(score.total_score)
        grade_val = score.grade
        steps.append(
            StepResult(
                name="reproduction_score",
                ok=True,
                returncode=0,
                duration_seconds=0.0,
                message=f"total={score_val:.2f} grade={grade_val}",
                artifacts=[
                    str(project_dir / "reproduction_score.json"),
                    str(project_dir / "reproduction_score.md"),
                ],
            )
        )
    except Exception as exc:
        steps.append(
            StepResult(
                name="reproduction_score",
                ok=False,
                returncode=-1,
                duration_seconds=0.0,
                message=f"failed: {exc}",
            )
        )

    # ---- Step G: copy artefacts to case output
    files = _copy_artifacts_to_case(project_dir, output_dir)
    run_log_path = output_dir / "run_log.md"
    finished = datetime.now(timezone.utc).isoformat()
    _write_run_log(
        run_log_path,
        mode="offline",
        paper_source=str(sample_paper_info_path),
        project_dir=project_dir,
        output_dir=output_dir,
        command_str=command_str,
        started_at=started,
        finished_at=finished,
        steps=steps,
        warnings=warnings,
        score=score_val,
        grade=grade_val,
    )
    files.append(str(run_log_path))

    # case_summary.json
    case_summary_path = output_dir / "case_summary.json"
    overall_ok = all(s.ok for s in steps)
    result = CaseStudyResult(
        mode="offline",
        paper_source=str(sample_paper_info_path),
        project_dir=str(project_dir),
        output_dir=str(output_dir),
        score=score_val,
        grade=grade_val,
        files=files,
        run_log_path=str(run_log_path),
        case_summary_path=str(case_summary_path),
        warnings=warnings,
        success=overall_ok,
        message=("all steps ok" if overall_ok else "one or more steps failed"),
        steps=steps,
        started_at=started,
        finished_at=finished,
        command=command_str,
    )
    case_summary_path.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return result


# ---------------------------------------------------------------------------
# Mode: arxiv (opt-in network)
# ---------------------------------------------------------------------------


def _run_arxiv(
    *,
    arxiv_id: str,
    project_dir: Path,
    output_dir: Path,
    force: bool,
    timeout_seconds: int,
    command_str: str,
) -> CaseStudyResult:
    from app.arxiv_fetcher import (
        ArxivDownloadError,
        ArxivInputError,
        download_arxiv_pdf,
        normalize_arxiv_id,
    )
    from app.schemas import PaperInfo
    from app.code_generator import generate_pytorch_project
    from app.report_generator import write_reproduction_report
    from app.paper_extractor import get_extractor
    from app.pdf_parser import extract_paper_document_from_pdf
    from app.reproduction_evaluator import evaluate_reproduction_project

    started = datetime.now(timezone.utc).isoformat()
    steps: List[StepResult] = []
    warnings: List[str] = []

    if project_dir.exists() and not force:
        return CaseStudyResult(
            mode="arxiv",
            paper_source=arxiv_id,
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=(
                f"project_dir already exists: {project_dir}. "
                "Re-run with --force to overwrite."
            ),
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )

    # ---- A: normalise + download PDF
    t0 = time.time()
    try:
        arxiv_id_clean = normalize_arxiv_id(arxiv_id)
    except ArxivInputError as exc:
        return CaseStudyResult(
            mode="arxiv",
            paper_source=arxiv_id,
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"invalid arXiv input: {exc}",
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
    try:
        pdf_path = download_arxiv_pdf(arxiv_id_clean, force=force)
    except ArxivInputError as exc:
        return CaseStudyResult(
            mode="arxiv",
            paper_source=arxiv_id_clean,
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"invalid arXiv input: {exc}",
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
    except ArxivDownloadError as exc:
        return CaseStudyResult(
            mode="arxiv",
            paper_source=arxiv_id_clean,
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"arxiv download failed: {exc}",
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
    steps.append(
        StepResult(
            name="arxiv_download",
            ok=True,
            returncode=0,
            duration_seconds=time.time() - t0,
            message=f"pdf at {pdf_path}",
        )
    )

    # ---- B: parse + extract
    t0 = time.time()
    try:
        document = extract_paper_document_from_pdf(str(pdf_path))
        ext = get_extractor()  # mock by default
        paper: PaperInfo = ext.extract_from_document(document)
    except Exception as exc:
        return CaseStudyResult(
            mode="arxiv",
            paper_source=arxiv_id_clean,
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"PDF parse / extract failed: {exc}",
            steps=steps,
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
    steps.append(
        StepResult(
            name="parse_and_extract",
            ok=True,
            returncode=0,
            duration_seconds=time.time() - t0,
            message=f"model={paper.model_name} task={paper.task_type}",
        )
    )

    # ---- C: generate project
    t0 = time.time()
    try:
        project_dir, _ = _generate_project(paper, project_dir, force=force)
        # Also write the section-aware report if we have the document.
        try:
            from app.schemas import DocumentSummary

            summary = DocumentSummary(
                title=document.title,
                abstract_preview=(document.abstract or "")[:500] or None,
                section_names=[s.name for s in document.sections],
                table_count=len(document.tables),
                hyperparameter_count=len(document.candidate_hyperparameters),
                parser_mode="section-aware",
                warnings=list(document.warnings),
            )
            from app.code_generator import generate_pytorch_project as _gp

            proj = _gp(paper, output_root=str(project_dir))
            write_reproduction_report(
                paper,
                proj,
                path=str(project_dir / "reproduction_report.md"),
                parser_mode="section-aware",
                document_summary={
                    "title": summary.title,
                    "abstract_preview": summary.abstract_preview,
                    "section_names": list(summary.section_names),
                    "table_count": summary.table_count,
                    "hyperparameters": [
                        h.model_dump() for h in document.candidate_hyperparameters
                    ],
                    "warnings": list(summary.warnings),
                },
            )
        except Exception as exc:
            warnings.append(f"section-aware report rewrite failed (non-fatal): {exc}")
        steps.append(
            StepResult(
                name="generate_project",
                ok=True,
                returncode=0,
                duration_seconds=time.time() - t0,
                message=f"project at {project_dir}",
            )
        )
    except Exception as exc:
        return CaseStudyResult(
            mode="arxiv",
            paper_source=arxiv_id_clean,
            project_dir=str(project_dir),
            output_dir=str(output_dir),
            success=False,
            message=f"generate_pytorch_project failed: {exc}",
            steps=steps,
            command=command_str,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )

    # ---- D: smoke test (only if the project has the test file)
    if (project_dir / "tests" / "test_smoke.py").is_file():
        smoke = _run(
            "smoke_test",
            [sys.executable, "-m", "pytest", "tests/test_smoke.py", "-q"],
            cwd=project_dir,
            timeout_seconds=timeout_seconds,
        )
        steps.append(smoke)
    else:
        steps.append(
            StepResult(
                name="smoke_test",
                ok=True,
                returncode=0,
                duration_seconds=0.0,
                message="skipped (no tests/test_smoke.py)",
            )
        )

    # ---- E: reproduction score
    score_val: Optional[float] = None
    grade_val: Optional[str] = None
    try:
        score = evaluate_reproduction_project(
            project_dir=str(project_dir),
            run_tests=False,
            run_train=False,
            run_evaluate=False,
            timeout_seconds=timeout_seconds,
        )
        score_val = float(score.total_score)
        grade_val = score.grade
        steps.append(
            StepResult(
                name="reproduction_score",
                ok=True,
                returncode=0,
                duration_seconds=0.0,
                message=f"total={score_val:.2f} grade={grade_val}",
                artifacts=[
                    str(project_dir / "reproduction_score.json"),
                    str(project_dir / "reproduction_score.md"),
                ],
            )
        )
    except Exception as exc:
        steps.append(
            StepResult(
                name="reproduction_score",
                ok=False,
                returncode=-1,
                duration_seconds=0.0,
                message=f"failed: {exc}",
            )
        )

    # ---- F: copy artefacts
    files = _copy_artifacts_to_case(project_dir, output_dir)
    run_log_path = output_dir / "run_log.md"
    finished = datetime.now(timezone.utc).isoformat()
    _write_run_log(
        run_log_path,
        mode="arxiv",
        paper_source=arxiv_id_clean,
        project_dir=project_dir,
        output_dir=output_dir,
        command_str=command_str,
        started_at=started,
        finished_at=finished,
        steps=steps,
        warnings=warnings,
        score=score_val,
        grade=grade_val,
    )
    files.append(str(run_log_path))

    case_summary_path = output_dir / "case_summary.json"
    overall_ok = all(s.ok for s in steps)
    result = CaseStudyResult(
        mode="arxiv",
        paper_source=arxiv_id_clean,
        project_dir=str(project_dir),
        output_dir=str(output_dir),
        score=score_val,
        grade=grade_val,
        files=files,
        run_log_path=str(run_log_path),
        case_summary_path=str(case_summary_path),
        warnings=warnings,
        success=overall_ok,
        message=("all steps ok" if overall_ok else "one or more steps failed"),
        steps=steps,
        started_at=started,
        finished_at=finished,
        command=command_str,
    )
    case_summary_path.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_case_study(
    *,
    mode: str = "offline",
    arxiv_id: Optional[str] = None,
    sample_paper_info_path: str | Path = DEFAULT_SAMPLE,
    project_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    force: bool = False,
    allow_network: bool = False,
    timeout_seconds: int = 240,
) -> CaseStudyResult:
    """Run a case study.

    Parameters
    ----------
    mode:
        ``"offline"`` (default) or ``"arxiv"``.
    arxiv_id:
        Required for ``mode="arxiv"``. Must satisfy
        ``app.arxiv_fetcher.normalize_arxiv_id``.
    sample_paper_info_path:
        Path to the JSON file used as the offline PaperInfo source.
    project_dir:
        Where to generate the project. Defaults to
        ``generated_projects/case_study_textcnn_reproduction`` (offline)
        or ``generated_projects/case_study_<arxiv_id>_reproduction``.
    output_dir:
        Where to put the case-study bundle (PaperInfo, plan, report,
        score, run log). Defaults to
        ``docs/case_studies/generated/offline_textcnn`` (offline) or
        ``docs/case_studies/generated/arxiv_<id>``.
    force:
        Overwrite ``project_dir`` and ``output_dir`` if they exist.
    allow_network:
        Required for ``mode="arxiv"`` (defence in depth — ``arxiv``
        is meant to be a deliberate, opt-in network action).
    timeout_seconds:
        Per-subprocess timeout.
    """
    command_str = "python scripts/run_case_study.py " + " ".join(
        [
            f"--mode {mode}",
            *(["--arxiv-id", str(arxiv_id)] if arxiv_id else []),
            f"--timeout {int(timeout_seconds)}",
            "--force" if force else "",
        ]
    ).strip()

    mode_norm = mode.lower().strip()
    if mode_norm not in {"offline", "arxiv"}:
        return CaseStudyResult(
            mode=mode_norm,
            paper_source=str(sample_paper_info_path),
            project_dir=str(project_dir or ""),
            output_dir=str(output_dir or ""),
            success=False,
            message=f"unknown mode: {mode}. Use 'offline' or 'arxiv'.",
        )

    if mode_norm == "arxiv":
        if not allow_network:
            return CaseStudyResult(
                mode="arxiv",
                paper_source=str(arxiv_id or ""),
                project_dir=str(project_dir or ""),
                output_dir=str(output_dir or ""),
                success=False,
                message=(
                    "arxiv mode requires --allow-network. "
                    "Re-run with --mode arxiv --allow-network --force."
                ),
            )
        if not arxiv_id:
            return CaseStudyResult(
                mode="arxiv",
                paper_source="",
                project_dir=str(project_dir or ""),
                output_dir=str(output_dir or ""),
                success=False,
                message="--arxiv-id is required for arxiv mode.",
            )
        # Default project_dir / output_dir for arxiv.
        arxiv_id_clean_safe = re.sub(r"[^A-Za-z0-9._-]", "_", arxiv_id)
        project_dir = (
            Path(project_dir)
            if project_dir
            else DEFAULT_OUTPUT_BASE
            / f"case_study_{arxiv_id_clean_safe}_reproduction"
        )
        output_dir = (
            Path(output_dir)
            if output_dir
            else DEFAULT_CASE_BASE / f"arxiv_{arxiv_id_clean_safe}"
        )
        return _run_arxiv(
            arxiv_id=str(arxiv_id),
            project_dir=Path(project_dir),
            output_dir=Path(output_dir),
            force=force,
            timeout_seconds=timeout_seconds,
            command_str=command_str,
        )

    # offline
    project_dir = (
        Path(project_dir)
        if project_dir
        else DEFAULT_OUTPUT_BASE / "case_study_textcnn_reproduction"
    )
    output_dir = (
        Path(output_dir)
        if output_dir
        else DEFAULT_CASE_BASE / "offline_textcnn"
    )
    return _run_offline(
        sample_paper_info_path=Path(sample_paper_info_path),
        project_dir=project_dir,
        output_dir=output_dir,
        force=force,
        timeout_seconds=timeout_seconds,
        command_str=command_str,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_summary(result: CaseStudyResult) -> None:
    print("=" * 70)
    print(f"Paper2Code-Agent · case study ({result.mode})")
    print("=" * 70)
    print(f"paper_source : {result.paper_source}")
    print(f"project_dir  : {result.project_dir}")
    print(f"output_dir   : {result.output_dir}")
    if result.score is not None and result.grade is not None:
        print(f"score        : {result.score:.2f} (grade {result.grade})")
    print("-" * 70)
    for s in result.steps:
        flag = "OK " if s.ok else "ERR"
        print(
            f"[{flag}] {s.name:<22} "
            f"rc={s.returncode:>3} "
            f"({s.duration_seconds:6.2f}s)"
        )
        if s.message:
            print(f"        {s.message[:200]}")
    print("-" * 70)
    if result.warnings:
        print("warnings:")
        for w in result.warnings:
            print(f"  - {w}")
    print("=" * 70)
    print(f"OVERALL: {'OK' if result.success else 'FAILED'} - {result.message}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Paper2Code case study. Default mode is offline "
            "(no network, no LLM, no Claude Code, no HuggingFace). "
            "Use --mode arxiv --allow-network to opt into arXiv "
            "downloads."
        )
    )
    parser.add_argument("--mode", default="offline", choices=["offline", "arxiv"])
    parser.add_argument(
        "--arxiv-id", default=None, help="arXiv id / URL (only used in --mode arxiv)."
    )
    parser.add_argument(
        "--sample",
        default=str(DEFAULT_SAMPLE),
        help="Path to the sample_paper_info.json used in offline mode.",
    )
    parser.add_argument(
        "--project-dir", default=None, help="Override the generated project directory."
    )
    parser.add_argument(
        "--output-dir", default=None, help="Override the case-study output directory."
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite existing project / output dirs."
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Required for --mode arxiv. Defence in depth against accidental network calls.",
    )
    parser.add_argument(
        "--timeout", type=int, default=240, help="Per-subprocess timeout in seconds."
    )
    args = parser.parse_args(argv)

    result = run_case_study(
        mode=args.mode,
        arxiv_id=args.arxiv_id,
        sample_paper_info_path=args.sample,
        project_dir=args.project_dir,
        output_dir=args.output_dir,
        force=args.force,
        allow_network=args.allow_network,
        timeout_seconds=args.timeout,
    )
    _print_summary(result)
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
