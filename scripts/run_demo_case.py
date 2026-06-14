"""Offline demo case for Paper2Code-Agent.

Goal
----
Demonstrate the full Paper2Code pipeline **with no network and no LLM**:

* Read ``examples/sample_paper_info.json`` as a :class:`PaperInfo`.
* Generate a runnable PyTorch project under ``generated_projects/``.
* Run the generated project's smoke test.
* Run the generated project's training script.
* Run the generated project's evaluation script.
* Run the offline :class:`ReproductionScore` evaluator.
* Print / persist all the artefacts.

Usage
-----

::

    python scripts/run_demo_case.py
    python scripts/run_demo_case.py --output generated_projects/demo_textcnn_reproduction --force
    python scripts/run_demo_case.py --output <path> --force --skip-runtime

This script is **intentionally offline**:

* No arXiv / HuggingFace network calls.
* No real LLM or Claude Code invocation.
* All subprocess calls use ``shell=False`` and a timeout.
* The generated project uses the toy in-memory dataset by default.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE = REPO_ROOT / "examples" / "sample_paper_info.json"
DEFAULT_OUTPUT = REPO_ROOT / "generated_projects" / "demo_textcnn_reproduction"

# Make ``app`` importable when this script is launched from any CWD.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_str(p: Path) -> str:
    return str(p)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class StepResult:
    """The result of a single step in the demo case."""

    name: str
    ok: bool
    returncode: int
    duration_seconds: float
    message: str = ""
    artifacts: list[str] = field(default_factory=list)


@dataclass
class DemoResult:
    """End-to-end demo result.

    The :attr:`project_dir` and :attr:`score` fields are the two
    artefacts most callers care about.
    """

    project_dir: str
    sample_paper_info_path: str
    paper_info: dict
    steps: list[StepResult]
    score: Optional[dict] = None
    score_markdown_path: Optional[str] = None
    success: bool = False
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "project_dir": self.project_dir,
            "sample_paper_info_path": self.sample_paper_info_path,
            "paper_info": self.paper_info,
            "steps": [
                {
                    "name": s.name,
                    "ok": s.ok,
                    "returncode": s.returncode,
                    "duration_seconds": round(s.duration_seconds, 3),
                    "message": s.message,
                    "artifacts": s.artifacts,
                }
                for s in self.steps
            ],
            "score": self.score,
            "score_markdown_path": self.score_markdown_path,
            "success": self.success,
            "message": self.message,
        }


# ---------------------------------------------------------------------------
# Subprocess helper
# ---------------------------------------------------------------------------


def _run(
    name: str,
    command: list[str],
    cwd: Path,
    timeout_seconds: int,
) -> StepResult:
    """Run a command safely and return a :class:`StepResult`.

    * ``shell=False`` (list argv only).
    * Never raises for non-zero exit codes.
    * Times out cleanly with a marked message.
    """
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
        msg = (completed.stderr or "").strip().splitlines()[-1] if not ok else ""
        return StepResult(
            name=name,
            ok=ok,
            returncode=int(completed.returncode),
            duration_seconds=duration,
            message=msg[:400],
            artifacts=[],
        )
    except subprocess.TimeoutExpired as exc:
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
# Core entry point
# ---------------------------------------------------------------------------


def run_demo_case(
    sample_paper_info_path: str | Path = DEFAULT_SAMPLE,
    output_dir: str | Path = DEFAULT_OUTPUT,
    force: bool = False,
    skip_runtime: bool = False,
    timeout_seconds: int = 180,
) -> DemoResult:
    """Run the full offline demo case.

    Parameters
    ----------
    sample_paper_info_path:
        Path to a JSON file that can be parsed as :class:`PaperInfo`.
    output_dir:
        Where to put the generated project.
    force:
        If ``True``, remove ``output_dir`` before generating.
    skip_runtime:
        If ``True``, skip the smoke test / train / evaluate subprocess
        steps. Still computes the reproduction score (the score is
        fully static when the score request runs with
        ``run_tests=False``).
    timeout_seconds:
        Per-subprocess timeout in seconds.
    """
    sample_path = Path(sample_paper_info_path)
    if not sample_path.is_file():
        return DemoResult(
            project_dir=str(output_dir),
            sample_paper_info_path=str(sample_path),
            paper_info={},
            steps=[],
            success=False,
            message=f"sample_paper_info_path not found: {sample_path}",
        )

    out = Path(output_dir)
    if out.exists():
        if force:
            shutil.rmtree(out, ignore_errors=True)
        else:
            # Reuse: do not delete. The downstream generator will
            # overwrite the project directory anyway.
            pass

    steps: list[StepResult] = []

    # ---- Step A: parse sample into PaperInfo
    t0 = time.time()
    try:
        from app.schemas import PaperInfo

        paper = PaperInfo.model_validate_json(sample_path.read_text(encoding="utf-8"))
        paper_dict = paper.model_dump()
    except Exception as exc:
        return DemoResult(
            project_dir=str(out),
            sample_paper_info_path=str(sample_path),
            paper_info={},
            steps=steps,
            success=False,
            message=f"failed to parse sample_paper_info.json: {exc}",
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

    # ---- Step B: generate the PyTorch project
    t0 = time.time()
    try:
        from app.code_generator import generate_pytorch_project
        from app.report_generator import write_reproduction_report

        project = generate_pytorch_project(paper, output_root=str(out.parent))
        # ``output_dir`` is the user-supplied target. ``generate_pytorch_project``
        # appends a project_name subdir. We honour the user target by renaming.
        generated = Path(project.output_dir)
        if generated.resolve() != out.resolve():
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                shutil.rmtree(out, ignore_errors=True)
            shutil.move(str(generated), str(out))
            project_dir = out
            # Files created refer to the original path; rewrite report_path
            project = project.model_copy(update={"output_dir": str(out)})
        else:
            project_dir = generated

        # Write reproduction report.
        report_path = out / "reproduction_report.md"
        write_reproduction_report(paper, project, path=str(report_path))

        # PaperInfo as a standalone file.
        (out / "paper_info.json").write_text(
            paper.model_dump_json(indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        steps.append(
            StepResult(
                name="generate_project",
                ok=True,
                returncode=0,
                duration_seconds=time.time() - t0,
                message=f"project at {project_dir}",
                artifacts=[
                    str(p)
                    for p in sorted(project_dir.rglob("*"))
                    if p.is_file()
                ][:20],
            )
        )
    except Exception as exc:  # pragma: no cover - defensive
        return DemoResult(
            project_dir=str(out),
            sample_paper_info_path=str(sample_path),
            paper_info=paper_dict,
            steps=steps,
            success=False,
            message=f"generate_pytorch_project failed: {exc}",
        )

    if not skip_runtime:
        # ---- Step C: smoke test
        smoke = _run(
            "smoke_test",
            [sys.executable, "-m", "pytest", "tests/test_smoke.py", "-q"],
            cwd=out,
            timeout_seconds=timeout_seconds,
        )
        steps.append(smoke)

        # ---- Step D: train
        train_step = _run(
            "train",
            [sys.executable, "-m", "src.train", "--config", "configs/default.yaml"],
            cwd=out,
            timeout_seconds=timeout_seconds,
        )
        steps.append(train_step)

    # ---- Step E: evaluate (only if we did runtime)
    if not skip_runtime:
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
            cwd=out,
            timeout_seconds=timeout_seconds,
        )
        steps.append(eval_step)
    else:
        steps.append(
            StepResult(
                name="evaluate",
                ok=True,
                returncode=0,
                duration_seconds=0.0,
                message="skipped (--skip-runtime)",
            )
        )

    # ---- Step F: reproduction score (offline evaluator)
    score_dict: Optional[dict] = None
    score_md: Optional[str] = None
    try:
        from app.reproduction_evaluator import evaluate_reproduction_project

        score = evaluate_reproduction_project(
            project_dir=str(out),
            run_tests=False,  # already ran above
            run_train=False,
            run_evaluate=False,
            timeout_seconds=timeout_seconds,
        )
        score_dict = score.model_dump()
        score_md = score.score_markdown_path
        score_step = StepResult(
            name="reproduction_score",
            ok=True,
            returncode=0,
            duration_seconds=0.0,
            message=f"total={score.total_score:.2f} grade={score.grade}",
            artifacts=[
                str(out / "reproduction_score.json"),
                str(out / "reproduction_score.md"),
            ],
        )
    except Exception as exc:
        score_step = StepResult(
            name="reproduction_score",
            ok=False,
            returncode=-1,
            duration_seconds=0.0,
            message=f"failed: {exc}",
        )
    steps.append(score_step)

    overall_ok = all(s.ok for s in steps)
    return DemoResult(
        project_dir=str(out),
        sample_paper_info_path=str(sample_path),
        paper_info=paper_dict,
        steps=steps,
        score=score_dict,
        score_markdown_path=score_md,
        success=overall_ok,
        message=("all steps ok" if overall_ok else "one or more steps failed"),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_summary(result: DemoResult) -> None:
    print("=" * 70)
    print("Paper2Code-Agent · offline demo case")
    print("=" * 70)
    print(f"sample_paper_info_path: {result.sample_paper_info_path}")
    print(f"project_dir:            {result.project_dir}")
    if result.paper_info:
        print(f"paper title:            {result.paper_info.get('title', '')}")
        print(f"paper model:            {result.paper_info.get('model_name', '')}")
    print("-" * 70)
    for s in result.steps:
        flag = "OK " if s.ok else "ERR"
        print(
            f"[{flag}] {s.name:<22} "
            f"rc={s.returncode:>3} "
            f"({s.duration_seconds:6.2f}s)"
        )
        if s.message:
            print(f"        {s.message}")
    print("-" * 70)
    if result.score is not None:
        print(
            f"reproduction_score total={result.score['total_score']:.2f} "
            f"grade={result.score['grade']}"
        )
    if result.score_markdown_path:
        print(f"reproduction_score.md  {result.score_markdown_path}")
    print("=" * 70)
    print(f"OVERALL: {'OK' if result.success else 'FAILED'} - {result.message}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the offline Paper2Code demo case (no network, no LLM, "
            "no Claude Code)."
        ),
    )
    parser.add_argument(
        "--sample",
        default=_make_str(DEFAULT_SAMPLE),
        help="Path to sample_paper_info.json (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default=_make_str(DEFAULT_OUTPUT),
        help="Output directory for the generated project "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove output directory before generating.",
    )
    parser.add_argument(
        "--skip-runtime",
        action="store_true",
        help="Skip smoke test / train / evaluate. Still computes "
        "the reproduction score.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Per-subprocess timeout in seconds (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    result = run_demo_case(
        sample_paper_info_path=args.sample,
        output_dir=args.output,
        force=args.force,
        skip_runtime=args.skip_runtime,
        timeout_seconds=args.timeout,
    )
    _print_summary(result)
    # Persist a small summary json for inspection.
    try:
        summary_path = Path(args.output) / "demo_case_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
            default=str,
        )
    except Exception:  # pragma: no cover - non-fatal
        pass
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
