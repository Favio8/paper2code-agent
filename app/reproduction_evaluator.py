"""Reproduction quality evaluation for generated projects.

The evaluator inspects a generated Paper2Code project and returns a
:class:`ReproductionScore` composed of seven weighted dimensions. It is
designed to be **safe to run offline**:

* No real HuggingFace download.
* No real LLM or Claude Code calls.
* subprocess is invoked with ``shell=False`` and a configurable timeout.
* Failures are captured as warnings, not exceptions.

Dimensions
----------

* ``project_structure``  (0.15) — key files present
* ``paperinfo_coverage`` (0.20) — non-empty fields in ``paper_info.json``
* ``code_component``     (0.15) — static check for key components
* ``architecture_align`` (0.15) — model.py matches PaperInfo model_name
* ``dataset_adapter``    (0.10) — toy default + registry + matched spec
* ``runtime_smoke``      (0.15) — runs the generated project's pytest
* ``readiness``          (0.10) — runs train.py and evaluate.py

Total score = sum(score * weight). Grade bands: A/B/C/D/F at
0.85/0.70/0.55/0.40.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .schemas import ReproductionScore, ScoreItem


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


SCORE_MARKER_START = "<!-- reproduction-score:start -->"
SCORE_MARKER_END = "<!-- reproduction-score:end -->"


# (dimension name, weight)
DIMENSIONS: Tuple[Tuple[str, float], ...] = (
    ("project_structure", 0.15),
    ("paperinfo_coverage", 0.20),
    ("code_component", 0.15),
    ("architecture_align", 0.15),
    ("dataset_adapter", 0.10),
    ("runtime_smoke", 0.15),
    ("readiness", 0.10),
)


# Task types the text-classification MVP scaffold actually supports.
# Anything else (machine translation, sequence transduction,
# question answering, …) gets an explicit out-of-scope warning in the
# score report.
SUPPORTED_MVP_TASK_TYPES: Tuple[str, ...] = (
    "text classification",
    "sentiment classification",
    "sentence classification",
    "document classification",
)


def is_supported_mvp_task(task_type: Optional[str]) -> bool:
    """True if ``task_type`` is in the text-classification MVP scope.

    The check is case-insensitive and tolerates ``None`` / empty
    strings, which both count as "unknown" — i.e. *not* supported.
    """
    if not task_type:
        return False
    return task_type.strip().lower() in {t.lower() for t in SUPPORTED_MVP_TASK_TYPES}


OUT_OF_SCOPE_WARNING = (
    "The detected task type is outside the current text-classification MVP scope. "
    "The score measures scaffold runnability and structural coverage, not original "
    "task metric reproduction (e.g. BLEU for machine translation)."
)


# Files that the generated project is expected to have.
REQUIRED_FILES: Tuple[str, ...] = (
    "README.md",
    "paper_info.json",
    "reproduction_plan.md",
    "reproduction_report.md",
    "configs/default.yaml",
    "src/model.py",
    "src/dataset.py",
    "src/dataset_registry.py",
    "src/train.py",
    "src/evaluate.py",
    "tests/test_smoke.py",
)


# PaperInfo fields the coverage check inspects (Phase 7 list).
COVERAGE_FIELDS: Tuple[str, ...] = (
    "title",
    "abstract",
    "task_type",
    "domain",
    "model_name",
    "model_architecture",
    "dataset",
    "loss_function",
    "metrics",
    "optimizer",
    "key_contributions",
    "reproduction_assumptions",
    "unsupported_or_unclear_parts",
)


# Optional PaperInfo fields: present => evidence, missing => no penalty.
OPTIONAL_COVERAGE_FIELDS: Tuple[str, ...] = (
    "batch_size",
    "epochs",
    "learning_rate",
)


# Architecture keyword → (regex to look for in model.py).
ARCH_PATTERNS: Tuple[Tuple[str, str, str], ...] = (
    ("textcnn", r"(?i)\bConv1d\b", "textcnn / cnn / convolution"),
    ("cnn", r"(?i)\bConv1d\b", "textcnn / cnn / convolution"),
    ("convolution", r"(?i)\bConv1d\b", "textcnn / cnn / convolution"),
    ("lstm", r"(?i)\bLSTM\b", "lstm / bilstm / recurrent"),
    ("bilstm", r"(?i)\bLSTM\b", "lstm / bilstm / recurrent"),
    ("recurrent", r"(?i)\bLSTM\b", "lstm / bilstm / recurrent"),
    ("transformer", r"(?i)\bTransformer|MultiheadAttention|nn\.attention", "transformer / attention"),
    ("attention", r"(?i)\bTransformer|MultiheadAttention|nn\.attention", "transformer / attention"),
    ("bert", r"(?i)\bTransformer|MultiheadAttention|nn\.attention|Bert", "bert"),
    ("mlp", r"(?i)\bLinear\b", "mlp / feedforward"),
    ("feedforward", r"(?i)\bLinear\b", "mlp / feedforward"),
    ("graph", r"(?i)\bGCN\b|\bGAT\b|graph", "graph / gcn / gat"),
    ("gcn", r"(?i)\bGCN\b|\bGAT\b|graph", "graph / gcn / gat"),
    ("gat", r"(?i)\bGCN\b|\bGAT\b|graph", "graph / gcn / gat"),
)


# Code components the static check looks for.
MODEL_COMPONENTS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("class", re.compile(r"^\s*class\s+\w+", re.MULTILINE)),
    ("forward", re.compile(r"\bforward\s*\(", re.IGNORECASE)),
    ("embedding", re.compile(r"\b(?:nn\.Embedding|Embedding)\b", re.IGNORECASE)),
    (
        "conv_or_rnn_or_linear",
        re.compile(r"\b(?:Conv1d|LSTM|Transformer|MultiheadAttention|Linear)\b", re.IGNORECASE),
    ),
)


DATASET_COMPONENTS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("Dataset", re.compile(r"\bDataset\b", re.IGNORECASE)),
    ("DataLoader", re.compile(r"\bDataLoader\b", re.IGNORECASE)),
    ("tokenize", re.compile(r"\btokeniz\w*\b", re.IGNORECASE)),
    (
        "dataloader_factory",
        re.compile(r"\b(?:create_dataloaders|make_dataloader)\b", re.IGNORECASE),
    ),
    (
        "huggingface_optional",
        re.compile(r"\b(?:huggingface|load_huggingface_dataset)\b", re.IGNORECASE),
    ),
)


TRAIN_COMPONENTS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("optimizer", re.compile(r"\b(?:torch\.optim|optimizer)\b", re.IGNORECASE)),
    ("loss", re.compile(r"\b(?:nn\.CrossEntropyLoss|criterion|loss_fn|compute_loss)\b", re.IGNORECASE)),
    ("backward", re.compile(r"\.backward\s*\(", re.IGNORECASE)),
    ("checkpoint", re.compile(r"torch\.save", re.IGNORECASE)),
)


EVALUATE_COMPONENTS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("accuracy_or_evaluate", re.compile(r"\b(?:accuracy|evaluate)\b", re.IGNORECASE)),
    ("no_grad", re.compile(r"\.no_grad\s*\(\s*\)", re.IGNORECASE)),
)


# ---------------------------------------------------------------------------
# Helpers: file IO
# ---------------------------------------------------------------------------


def load_project_text_files(project_dir: Path) -> Dict[str, str]:
    """Read key project files into a dict, missing files → empty string."""
    files: Dict[str, str] = {}
    for rel in REQUIRED_FILES:
        p = project_dir / rel
        if p.is_file():
            try:
                files[rel] = p.read_text(encoding="utf-8")
            except Exception:
                files[rel] = ""
        else:
            files[rel] = ""
    return files


def _safe_load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _safe_load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Helpers: subprocess
# ---------------------------------------------------------------------------


def run_command(
    command: List[str],
    cwd: Path,
    timeout_seconds: int,
) -> Tuple[int, str, str]:
    """Run ``command`` in ``cwd`` and return ``(exit_code, stdout, stderr)``.

    * Uses ``shell=False`` and a list argv.
    * Never raises for non-zero exit, missing binary, or timeout.
    * On timeout, returns exit code -1 with stderr annotated.
    * On FileNotFoundError (missing binary), returns -2.
    """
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
        return (
            int(completed.returncode),
            completed.stdout or "",
            completed.stderr or "",
        )
    except subprocess.TimeoutExpired as exc:
        return (
            -1,
            (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
            f"[timeout after {timeout_seconds}s]",
        )
    except FileNotFoundError as exc:
        return (-2, "", f"[binary not found: {exc}]")
    except Exception as exc:  # pragma: no cover - defensive
        return (-3, "", f"[subprocess error: {exc}]")


# ---------------------------------------------------------------------------
# Dimension scoring
# ---------------------------------------------------------------------------


def _score_project_structure(files: Dict[str, str]) -> ScoreItem:
    existing: List[str] = []
    missing: List[str] = []
    for rel in REQUIRED_FILES:
        if files.get(rel):
            existing.append(rel)
        else:
            missing.append(rel)
    score = len(existing) / max(len(REQUIRED_FILES), 1)
    return ScoreItem(
        name="project_structure",
        score=score,
        max_score=1.0,
        passed=score >= 0.5,
        evidence=[f"present: {p}" for p in existing[:6]]
        + ([f"… and {len(existing) - 6} more" ] if len(existing) > 6 else []),
        warnings=[f"missing: {m}" for m in missing],
    )


def _score_paperinfo_coverage(paper_info: Dict[str, Any]) -> ScoreItem:
    filled: List[str] = []
    empty: List[str] = []
    optional_present: List[str] = []
    for f in COVERAGE_FIELDS:
        v = paper_info.get(f)
        if v is None:
            empty.append(f)
        elif isinstance(v, (list, str)) and len(v) == 0:
            empty.append(f)
        else:
            filled.append(f)
    for f in OPTIONAL_COVERAGE_FIELDS:
        if paper_info.get(f) is not None:
            optional_present.append(f)
    score = len(filled) / max(len(COVERAGE_FIELDS), 1)
    return ScoreItem(
        name="paperinfo_coverage",
        score=score,
        max_score=1.0,
        passed=score >= 0.5,
        evidence=[f"filled: {f}" for f in filled]
        + ([f"optional present: {o}" for o in optional_present]),
        warnings=[f"empty: {e}" for e in empty],
    )


def _score_code_component(files: Dict[str, str]) -> ScoreItem:
    def _hit_rate(components: Tuple[Tuple[str, re.Pattern[str]], ...], text: str) -> Tuple[int, int, List[str]]:
        hits: List[str] = []
        n = len(components)
        hit = 0
        for name, pat in components:
            if pat.search(text or ""):
                hit += 1
                hits.append(name)
        return hit, n, hits

    model_text = files.get("src/model.py", "")
    dataset_text = files.get("src/dataset.py", "")
    train_text = files.get("src/train.py", "")
    evaluate_text = files.get("src/evaluate.py", "")

    m_hit, m_total, m_hits = _hit_rate(MODEL_COMPONENTS, model_text)
    d_hit, d_total, d_hits = _hit_rate(DATASET_COMPONENTS, dataset_text)
    t_hit, t_total, t_hits = _hit_rate(TRAIN_COMPONENTS, train_text)
    e_hit, e_total, e_hits = _hit_rate(EVALUATE_COMPONENTS, evaluate_text)

    total = m_total + d_total + t_total + e_total
    hit = m_hit + d_hit + t_hit + e_hit
    score = hit / max(total, 1)

    return ScoreItem(
        name="code_component",
        score=score,
        max_score=1.0,
        passed=score >= 0.5,
        evidence=[
            f"model.py: {m_hit}/{m_total} ({', '.join(m_hits) or 'none'})",
            f"dataset.py: {d_hit}/{d_total} ({', '.join(d_hits) or 'none'})",
            f"train.py: {t_hit}/{t_total} ({', '.join(t_hits) or 'none'})",
            f"evaluate.py: {e_hit}/{e_total} ({', '.join(e_hits) or 'none'})",
        ],
    )


def _score_architecture(
    paper_info: Dict[str, Any],
    files: Dict[str, str],
) -> ScoreItem:
    model_text = files.get("src/model.py", "")
    haystack = (model_text + "\n" + (paper_info.get("model_architecture") or "")).lower()
    declared = (paper_info.get("model_name") or "").lower()
    arch_field = (paper_info.get("model_architecture") or "").lower()

    if not declared and not arch_field:
        return ScoreItem(
            name="architecture_align",
            score=0.5,
            max_score=1.0,
            passed=True,
            evidence=["no model_name/model_architecture in PaperInfo; defaulting to 0.5"],
            warnings=["could not determine target architecture from PaperInfo"],
        )

    matched_patterns: List[str] = []
    for keyword, pattern, label in ARCH_PATTERNS:
        if keyword in declared or keyword in arch_field:
            if re.search(pattern, model_text or ""):
                matched_patterns.append(label)
    if matched_patterns:
        score = min(1.0, len(matched_patterns) / max(1, len(set(matched_patterns))))
        # Single match gives 1.0 (capped at 1.0).  Multiple distinct
        # patterns are an over-cue — keep score in [0.5, 1.0].
        score = max(0.5, min(1.0, score))
        return ScoreItem(
            name="architecture_align",
            score=score,
            max_score=1.0,
            passed=score >= 0.5,
            evidence=[f"matched: {m}" for m in matched_patterns],
            warnings=[],
        )

    # No keyword matched at all — unknown architecture, give neutral 0.5.
    return ScoreItem(
        name="architecture_align",
        score=0.5,
        max_score=1.0,
        passed=True,
        evidence=["no architecture keyword detected in PaperInfo.model_name/architecture"],
        warnings=["could not judge architecture alignment; defaulting to 0.5"],
    )


def _score_dataset_adapter(
    paper_info: Dict[str, Any],
    files: Dict[str, str],
    cfg: Dict[str, Any],
) -> ScoreItem:
    dataset_cfg = (cfg.get("dataset") or {}) if isinstance(cfg, dict) else {}
    source = str(dataset_cfg.get("source", "toy")).lower()
    use_hf = bool(dataset_cfg.get("use_huggingface", False))
    safe = source == "toy" and not use_hf

    parts: List[str] = []
    if safe:
        parts.append(("default toy mode is safe", 0.3))
    else:
        parts.append(("default toy mode is not safe (source/use_huggingface not toy)", 0.0))

    registry_text = files.get("src/dataset_registry.py", "")
    if registry_text.strip():
        parts.append(("dataset_registry.py present", 0.2))
    else:
        parts.append(("dataset_registry.py missing", 0.0))

    matched = "DATASET_SPEC = None" not in registry_text and "DATASET_SPEC" in registry_text
    if matched:
        parts.append(("DATASET_SPEC is populated", 0.3))
    else:
        parts.append(("DATASET_SPEC is None", 0.0))

    has_fields = all(
        dataset_cfg.get(k) not in (None, "")
        for k in ("hf_path", "text_field", "label_field")
    ) and "max_samples" in dataset_cfg
    if has_fields:
        parts.append(("config carries hf_path/text_field/label_field/max_samples", 0.2))
    else:
        parts.append(("config missing one of hf_path/text_field/label_field/max_samples", 0.0))

    score = sum(p[1] for p in parts)
    if not paper_info.get("dataset"):
        score = max(score, 0.5)
        parts.append(("PaperInfo.dataset is empty; partial credit", 0.0))

    evidence = [p[0] for p in parts]
    return ScoreItem(
        name="dataset_adapter",
        score=min(1.0, score),
        max_score=1.0,
        passed=score >= 0.5,
        evidence=evidence,
    )


def _score_runtime_smoke(
    project_dir: Path,
    files: Dict[str, str],
    run_tests: bool,
    timeout_seconds: int,
) -> ScoreItem:
    if not run_tests:
        return ScoreItem(
            name="runtime_smoke",
            score=0.5,
            max_score=1.0,
            passed=True,
            evidence=["skipped: run_tests=false"],
            warnings=["smoke test was not executed"],
        )
    if not (project_dir / "tests" / "test_smoke.py").is_file():
        return ScoreItem(
            name="runtime_smoke",
            score=0.0,
            max_score=1.0,
            passed=False,
            evidence=["tests/test_smoke.py not found"],
            warnings=["generated project has no smoke test file"],
        )
    code, _stdout, stderr = run_command(
        [sys.executable, "-m", "pytest", "tests/test_smoke.py", "-q"],
        cwd=project_dir,
        timeout_seconds=timeout_seconds,
    )
    if code == 0:
        return ScoreItem(
            name="runtime_smoke",
            score=1.0,
            max_score=1.0,
            passed=True,
            evidence=["pytest tests/test_smoke.py exited 0"],
        )
    if code == -1:
        return ScoreItem(
            name="runtime_smoke",
            score=0.0,
            max_score=1.0,
            passed=False,
            evidence=[f"pytest timed out after {timeout_seconds}s"],
            warnings=[stderr.strip()[:400] if stderr else "timeout"],
        )
    tail = (stderr or "").strip().splitlines()[-5:]
    return ScoreItem(
        name="runtime_smoke",
        score=0.0,
        max_score=1.0,
        passed=False,
        evidence=[f"pytest exit code {code}"],
        warnings=tail,
    )


def _score_readiness(
    project_dir: Path,
    run_train: bool,
    run_evaluate: bool,
    timeout_seconds: int,
) -> ScoreItem:
    train_score = 0.25
    eval_score = 0.25
    evidence: List[str] = []
    warnings: List[str] = []

    if run_train:
        code, _so, se = run_command(
            [sys.executable, "-m", "src.train", "--config", "configs/default.yaml"],
            cwd=project_dir,
            timeout_seconds=timeout_seconds,
        )
        if code == 0:
            train_score = 0.5
            evidence.append("src.train: ok")
        else:
            # Fall back to direct script.
            code2, _so2, se2 = run_command(
                [sys.executable, "src/train.py"],
                cwd=project_dir,
                timeout_seconds=timeout_seconds,
            )
            if code2 == 0:
                train_score = 0.5
                evidence.append("src.train (script): ok")
            else:
                train_score = 0.0
                last = (se or se2 or "").strip().splitlines()[-3:]
                warnings.append(f"src.train exit={code}/{code2}: " + " | ".join(last))
                evidence.append("src.train: failed")
    else:
        evidence.append("src.train: skipped (run_train=false)")
        warnings.append("train step was not executed")

    if run_evaluate:
        code, _so, se = run_command(
            [sys.executable, "-m", "src.evaluate", "--config", "configs/default.yaml"],
            cwd=project_dir,
            timeout_seconds=timeout_seconds,
        )
        if code == 0:
            eval_score = 0.5
            evidence.append("src.evaluate: ok")
        else:
            code2, _so2, se2 = run_command(
                [sys.executable, "src/evaluate.py"],
                cwd=project_dir,
                timeout_seconds=timeout_seconds,
            )
            if code2 == 0:
                eval_score = 0.5
                evidence.append("src.evaluate (script): ok")
            else:
                eval_score = 0.0
                last = (se or se2 or "").strip().splitlines()[-3:]
                warnings.append(f"src.evaluate exit={code}/{code2}: " + " | ".join(last))
                evidence.append("src.evaluate: failed")
    else:
        evidence.append("src.evaluate: skipped (run_evaluate=false)")
        warnings.append("evaluate step was not executed")

    score = train_score + eval_score
    return ScoreItem(
        name="readiness",
        score=score,
        max_score=1.0,
        passed=score >= 0.5,
        evidence=evidence,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


_WEIGHT_BY_NAME = dict(DIMENSIONS)


def _grade(total: float) -> str:
    if total >= 0.85:
        return "A"
    if total >= 0.70:
        return "B"
    if total >= 0.55:
        return "C"
    if total >= 0.40:
        return "D"
    return "F"


def _summary(items: List[ScoreItem], total: float, grade: str) -> str:
    by_score = sorted(items, key=lambda i: i.score)
    weakest = by_score[0] if by_score else None
    strongest = by_score[-1] if by_score else None
    bits: List[str] = []
    bits.append(f"Total {total:.2f} (grade {grade}).")
    if weakest is not None:
        bits.append(f"Weakest dimension: {weakest.name}={weakest.score:.2f}.")
    if strongest is not None and strongest is not weakest:
        bits.append(f"Strongest: {strongest.name}={strongest.score:.2f}.")
    if grade in {"A", "B"}:
        bits.append("Generated project is runnable and structurally complete.")
    elif grade in {"C", "D"}:
        bits.append("Generated project is partly runnable; some dimensions need attention.")
    else:
        bits.append("Generated project has significant gaps; address the items below before re-evaluating.")
    return " ".join(bits)


def _recommendations(items: List[ScoreItem], paper_info: Dict[str, Any]) -> List[str]:
    recs: List[str] = []
    by_name = {i.name: i for i in items}

    if by_name.get("paperinfo_coverage") and by_name["paperinfo_coverage"].score < 0.7:
        empty = [w.replace("empty: ", "") for w in by_name["paperinfo_coverage"].warnings]
        recs.append(
            "Re-run the extractor on a clearer PDF or arXiv source so the following PaperInfo fields are filled: "
            + ", ".join(empty[:6])
        )
    if by_name.get("architecture_align") and by_name["architecture_align"].score < 0.6:
        recs.append(
            "PaperInfo.model_name or model_architecture does not clearly map to a known architecture keyword. "
            "Either extend the Paper2Code extractor or hand-edit paper_info.json so the model name matches a "
            "recognised skeleton (TextCNN, BiLSTM, Transformer, …)."
        )
    if by_name.get("dataset_adapter") and by_name["dataset_adapter"].score < 0.7:
        recs.append(
            "Dataset adapter is incomplete. If the paper uses a known benchmark (SST-2, MRPC, AG News, "
            "IMDB, TREC, Yelp Polarity, DBpedia 14), add the alias to app.dataset_registry._SPECS."
        )
    if by_name.get("runtime_smoke") and by_name["runtime_smoke"].score < 1.0:
        recs.append(
            "The generated smoke test did not pass. Run "
            "`cd <project_dir> && pytest tests/test_smoke.py -q` to see the failure and fix "
            "src/dataset.py or src/model.py before re-evaluating."
        )
    if by_name.get("readiness") and by_name["readiness"].score < 0.5:
        recs.append(
            "Training or evaluation failed. Re-run the generated project with "
            "`python -m src.train --config configs/default.yaml` and inspect the traceback. "
            "Do not switch dataset.source away from \"toy\" unless the HuggingFace dataset is "
            "actually needed and `datasets` is installed."
        )
    if by_name.get("code_component") and by_name["code_component"].score < 0.6:
        recs.append(
            "Some key code components are missing. The generated model/dataset/train/evaluate "
            "files should each expose a small set of well-known symbols (see reproduction_evaluator.MODEL_COMPONENTS, "
            "DATASET_COMPONENTS, etc.)."
        )
    if by_name.get("project_structure") and by_name["project_structure"].score < 0.9:
        missing = [w.replace("missing: ", "") for w in by_name["project_structure"].warnings]
        recs.append("Missing project files: " + ", ".join(missing))

    if not recs:
        recs.append(
            "Score is healthy. Optional next steps: tune hyperparameters toward the paper's values "
            "and switch dataset.source to \"huggingface\" only after installing the `datasets` package."
        )
    return recs


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------


def evaluate_reproduction_project(
    project_dir: str,
    run_tests: bool = True,
    run_train: bool = True,
    run_evaluate: bool = True,
    timeout_seconds: int = 120,
) -> ReproductionScore:
    """Compute the :class:`ReproductionScore` for ``project_dir``.

    Safe to call with the generated project's own path. Will not raise
    on filesystem / subprocess errors — they are folded into the score
    items as warnings.
    """
    p = Path(project_dir)
    files = load_project_text_files(p) if p.is_dir() else {}

    paper_info = _safe_load_json(p / "paper_info.json") if p.is_dir() else {}
    cfg = _safe_load_yaml(p / "configs" / "default.yaml") if p.is_dir() else {}

    items: List[ScoreItem] = []
    items.append(_score_project_structure(files))
    items.append(_score_paperinfo_coverage(paper_info))
    items.append(_score_code_component(files))
    items.append(_score_architecture(paper_info, files))
    items.append(_score_dataset_adapter(paper_info, files, cfg))
    items.append(_score_runtime_smoke(p, files, run_tests=run_tests, timeout_seconds=timeout_seconds))
    items.append(
        _score_readiness(
            p,
            run_train=run_train,
            run_evaluate=run_evaluate,
            timeout_seconds=timeout_seconds,
        )
    )

    for it in items:
        it.weight = _WEIGHT_BY_NAME.get(it.name, 0.0)

    total = sum(it.score * it.weight for it in items)
    total = max(0.0, min(1.0, total))
    grade = _grade(total)
    summary = _summary(items, total, grade)
    recs = _recommendations(items, paper_info)

    # If the detected task is outside the text-classification MVP
    # scope (e.g. "machine translation" for the Transformer paper),
    # surface an explicit out-of-scope warning in the summary and the
    # recommendations, and append it to the report.  The total score
    # is intentionally not capped here — the MVP measures scaffold
    # runnability, not paper-faithful metric reproduction.
    task_type = paper_info.get("task_type") if isinstance(paper_info, dict) else None
    out_of_scope = not is_supported_mvp_task(task_type)
    if out_of_scope:
        summary = f"{summary} {OUT_OF_SCOPE_WARNING}"
        recs = list(recs) + [
            (
                f"Task type '{task_type}' is outside the text-classification MVP scope. "
                "The generated scaffold is a simplified architecture demo, not a real "
                "reproduction of the paper's original metrics (e.g. BLEU for machine "
                "translation). Do not interpret a high score as metric alignment."
            )
        ]

    score = ReproductionScore(
        project_dir=str(p),
        total_score=total,
        max_score=1.0,
        grade=grade,
        items=items,
        generated_at=datetime.now(timezone.utc).isoformat(),
        summary=summary,
        recommendations=recs,
    )
    # Persist JSON + markdown + append to report.
    json_path, md_path = save_reproduction_score(score)
    score.score_json_path = json_path
    score.score_markdown_path = md_path
    append_score_to_report(p, score)
    return score


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _format_score_markdown(score: ReproductionScore) -> str:
    parts: List[str] = []
    parts.append(f"# Reproduction Score: {score.project_dir}\n")
    parts.append(f"- **Total**: {score.total_score:.3f} / {score.max_score:.2f}\n")
    parts.append(f"- **Grade**: `{score.grade}`\n")
    parts.append(f"- **Generated at**: {score.generated_at}\n")
    parts.append(f"\n## Summary\n\n{score.summary}\n\n")

    # Surface the out-of-scope warning as a dedicated, high-visibility
    # block (above the dimensions table) so reviewers do not have to
    # read the full paragraph to spot it.
    if "outside the current text-classification MVP scope" in (score.summary or ""):
        parts.append(
            "> ⚠️ **Out-of-scope warning**: this paper's task is **not** "
            "covered by the text-classification MVP. The score measures "
            "scaffold runnability and structural coverage, **not** "
            "original task metric reproduction.\n\n"
        )

    parts.append("## Dimensions\n\n")
    parts.append("| Dimension | Score | Weight | Weighted | Passed | Notes |\n")
    parts.append("| --- | ---: | ---: | ---: | :---: | --- |\n")
    for it in score.items:
        weighted = it.score * it.weight
        note = "; ".join(it.warnings[:2]) if it.warnings else ""
        parts.append(
            f"| `{it.name}` | {it.score:.2f} | {it.weight:.2f} | {weighted:.3f} | "
            f"{'yes' if it.passed else 'no'} | {note} |\n"
        )

    parts.append("\n## Evidence per dimension\n\n")
    for it in score.items:
        parts.append(f"### `{it.name}` ({it.score:.2f} / {it.max_score:.2f})\n\n")
        if it.evidence:
            parts.append("Evidence:\n")
            for e in it.evidence:
                parts.append(f"- {e}\n")
        if it.warnings:
            parts.append("\nWarnings:\n")
            for w in it.warnings:
                parts.append(f"- {w}\n")
        parts.append("\n")

    if score.recommendations:
        parts.append("## Recommendations\n\n")
        for r in score.recommendations:
            parts.append(f"- {r}\n")
        parts.append("\n")

    if score.score_json_path:
        parts.append(f"\n_JSON saved at_: `{score.score_json_path}`\n")
    if score.score_markdown_path:
        parts.append(f"\n_Markdown saved at_: `{score.score_markdown_path}`\n")
    return "".join(parts)


def save_reproduction_score(score: ReproductionScore) -> Tuple[str, str]:
    """Write ``reproduction_score.json`` and ``reproduction_score.md``.

    Returns the absolute paths to the two files. Missing parent
    directories are created.
    """
    p = Path(score.project_dir)
    if not p.is_dir():
        return "", ""
    json_path = p / "reproduction_score.json"
    md_path = p / "reproduction_score.md"
    json_path.write_text(
        score.model_dump_json(indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(_format_score_markdown(score), encoding="utf-8")
    return str(json_path), str(md_path)


def append_score_to_report(project_dir: Path, score: ReproductionScore) -> None:
    """Append or replace the ``## Reproduction Score`` section in the
    generated project's ``reproduction_report.md``.

    Behaviour
    ---------
    * If the report does not exist, a minimal stub is created and the
      section is appended.
    * If the report already contains a previous Reproduction Score
      section, it is replaced (idempotent — calling this twice does
      not double the section).
    * A pair of HTML comments
      (``<!-- reproduction-score:start -->`` /
      ``<!-- reproduction-score:end -->``) bracket the section so we
      can find it deterministically.
    """
    p = Path(project_dir)
    if not p.is_dir():
        return
    report_path = p / "reproduction_report.md"

    section_lines: List[str] = []
    section_lines.append(f"\n{SCORE_MARKER_START}\n")
    section_lines.append("## Reproduction Score\n\n")
    section_lines.append(
        f"_Last evaluated at {score.generated_at}; total "
        f"{score.total_score:.2f} (grade {score.grade})._\n\n"
    )
    if "outside the current text-classification MVP scope" in (score.summary or ""):
        section_lines.append(
            "> ⚠️ **Out-of-scope warning**: this paper's task is **not** "
            "covered by the text-classification MVP. The score measures "
            "scaffold runnability and structural coverage, **not** original "
            "task metric reproduction (e.g. BLEU for machine translation).\n\n"
        )
    section_lines.append("| Dimension | Score | Weight | Passed |\n")
    section_lines.append("| --- | ---: | ---: | :---: |\n")
    for it in score.items:
        section_lines.append(
            f"| `{it.name}` | {it.score:.2f} | {it.weight:.2f} | "
            f"{'yes' if it.passed else 'no'} |\n"
        )
    if score.recommendations:
        section_lines.append("\n**Recommendations**\n\n")
        for r in score.recommendations:
            section_lines.append(f"- {r}\n")
    section_lines.append(
        f"\nSee `reproduction_score.json` and `reproduction_score.md` for full details.\n"
    )
    section_lines.append(f"{SCORE_MARKER_END}\n")
    section = "".join(section_lines)

    if report_path.is_file():
        existing = report_path.read_text(encoding="utf-8")
    else:
        existing = "# Reproduction Report\n"

    pattern = re.compile(
        re.escape(SCORE_MARKER_START) + r".*?" + re.escape(SCORE_MARKER_END) + r"\n?",
        re.DOTALL,
    )
    if pattern.search(existing):
        new_text = pattern.sub(section, existing)
    else:
        # Append at the end.
        if not existing.endswith("\n"):
            existing += "\n"
        new_text = existing + "\n" + section

    report_path.write_text(new_text, encoding="utf-8")
