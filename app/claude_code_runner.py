"""Local Claude Code runner for Paper2Code-Agent.

This module lets the generated PyTorch project be handed off to a
locally-installed `claude` (Claude Code) CLI for code-level
reproduction work. By default it only writes a high-quality prompt
file; invoking the CLI is opt-in via ``auto_run=True``.

Design goals
------------
* Never silently spawn the CLI. ``auto_run=False`` is the default.
* The shell command is constructed via a single helper
  (``_build_claude_command``) so the user can adapt it to whatever
  flags their local ``claude`` version supports.
* No shell, no API keys in logs, no network exfiltration helpers.
* Works even when ``claude`` is not installed: we just write the
  prompt and tell the caller where to find it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .schemas import ClaudeCodeRunResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROMPT_REL_PATH = Path("prompts") / "claude_code_reproduce.md"
LOG_FILENAME = "claude_code_run_log.md"
DEFAULT_TIMEOUT_SEC = 20 * 60  # 20 minutes


# Patterns that look like secrets. We strip them defensively from
# anything that ends up in the log so a stray env var never leaks.
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"ANTHROPIC_API_KEY\s*=\s*[^\s\"']+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{10,}", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def build_claude_code_reproduction_prompt(project_dir: str) -> str:
    """Build the Markdown prompt given to Claude Code.

    The prompt instructs the agent to read the project context, improve
    the PyTorch implementation against ``paper_info.json``, run tests,
    and write a structured log of its work.
    """
    p = Path(project_dir).resolve() if project_dir else Path.cwd()
    p_str = str(p)
    body = _PROMPT_TEMPLATE.replace("__PROJECT_DIR__", p_str)
    return body


_PROMPT_TEMPLATE = """# Task: AI Paper Reproduction with Claude Code

You are a **senior AI paper reproduction engineer** working inside a
Paper2Code-generated PyTorch skeleton at:

```
__PROJECT_DIR__
```

Your job is to improve the skeleton so it more faithfully reflects the
paper, make sure the smoke tests pass, and document everything you did.

## Step 1 — Read the project context

Read these files in order before touching any code:

1. `README.md` — what the project is
2. `reproduction_report.md` — assumptions and limits from the generator
3. `reproduction_plan.md` — concrete reproduction steps
4. `paper_info.json` — the structured Paper2Code extraction
5. `configs/default.yaml` — current training config
6. `src/model.py`, `src/dataset.py`, `src/dataset_registry.py`,
   `src/train.py`, `src/evaluate.py` — current code

## Step 2 — Improve the implementation

Compare the code to `paper_info.json` and align:

* **Model architecture** in `src/model.py` to the paper's spec
  (layers, kernel sizes, hidden dims, activation, dropout).
* **Loss function** to `paper_info.json.loss_function`
  (default `cross_entropy` is fine for classification).
* **Metrics** in `src/evaluate.py` to `paper_info.json.metrics`
  (at minimum `accuracy`; add F1 / precision / recall when listed).
* **Training config** in `configs/default.yaml` to the
  `batch_size`, `epochs`, `learning_rate`, `optimizer` fields in
  `paper_info.json`.
* **Dataset** in `src/dataset_registry.py` and `configs/default.yaml`
  to the dataset names listed in `paper_info.json.dataset`. The
  generated `DATASET_SPEC` should already be populated when a
  supported benchmark is recognised (SST-2, MRPC, AG News, IMDB,
  TREC, Yelp Polarity, DBpedia 14). If `DATASET_SPEC` is `None` but
  `paper_info.json.dataset` lists a known benchmark, propose the
  addition (do not run a download yourself — leave the config on
  `source: "toy"`).

If the paper info is incomplete or contradicts the code, document your
choice in `reproduction_report.md` under a new "Reproduction agent
notes" section. Do **not** invent numbers without flagging the
assumption.

## Step 3 — Run the tests

```bash
pytest tests/test_smoke.py -q
```

If anything fails, read the traceback, fix the code, and re-run. Do not
disable tests to make them pass.

## Step 4 — Run the training script

```bash
python -m src.train --config configs/default.yaml
```

If it crashes, fix the code (do **not** lower epochs to 0 or comment
out the training loop).

## Step 5 — Update documentation

Append a "Reproduction agent notes" section to
`reproduction_report.md` summarising what you changed and why.

If the project ships with `app/reproduction_evaluator` (Paper2Code-Agent
Phase 7), also re-run the evaluator after your edits and update
`reproduction_score.json` / `reproduction_score.md` so the score
reflects your improvements. Do **not** edit the score files by hand.

Create `claude_code_run_log.md` at the project root with this exact
structure:

```markdown
# Claude Code Run Log

## Run metadata
- timestamp: <ISO-8601 UTC>
- cwd: __PROJECT_DIR__
- executed_via: paper2code-agent.claude_code_runner

## Files modified
- <list every file you edited or created>

## Test results
- pytest tests/test_smoke.py: <PASS/FAIL> — <summary>

## Train results
- python -m src.train: <PASS/FAIL> — <summary>

## Reproduction limits (still standing)
- <list remaining gaps>

## Next manual steps
- <what a human should verify>
```

## Hard rules (do not violate)

* Do **not** download large datasets (no HuggingFace, no torchtext MR,
  no SST, no CIFAR download). The toy in-memory dataset is the only
  data source. The project may have a populated
  `src/dataset_registry.py` (DATASET_SPEC) and matching fields in
  `configs/default.yaml`, but the **default `dataset.source` must
  stay `"toy"`** and `use_huggingface: false`. Real dataset mode is
  only enabled by a human editing the config; never do that yourself.
* If a real dataset is needed to faithfully reproduce the paper,
  document that as a manual next step in `reproduction_report.md`
  (e.g. "set `dataset.source: \"huggingface\"` and run
  `pip install datasets`"). Never fetch it during your run.
* Do **not** make the smoke test (`pytest tests/test_smoke.py`)
  depend on the real dataset or on network access.
* Do **not** train large models. Stay within a few minutes of CPU
  training on the toy data.
* Do **not** access files outside `__PROJECT_DIR__`. Treat anything
  above that path as off-limits.
* Do **not** delete user files. You may only edit files inside the
  project directory.
* Do **not** `git push`, `git commit --amend`, or upload anything to
  any remote service.
* Do **not** write API keys, tokens, or secrets into any file,
  including the run log and the report.
* Do **not** start long-running background services (no Flask/uvicorn
  servers, no SSH daemons, no Jupyter).

## Final output

Reply (in your last message) with:

1. Files modified
2. Whether `pytest tests/test_smoke.py` passed
3. Whether `python -m src.train --config configs/default.yaml` ran
   successfully
4. Reproduction limits that still stand
5. Next manual steps a human should confirm
"""


def write_claude_code_prompt(project_dir: str) -> str:
    """Write the prompt to ``prompts/claude_code_reproduce.md`` and return its path."""
    p = Path(project_dir)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"project_dir does not exist or is not a directory: {project_dir}")

    prompt_text = build_claude_code_reproduction_prompt(str(p))
    out_path = p / PROMPT_REL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(prompt_text, encoding="utf-8")
    return str(out_path)


# ---------------------------------------------------------------------------
# Capability detection
# ---------------------------------------------------------------------------


def is_claude_available() -> bool:
    """Return True if a ``claude`` executable is on PATH."""
    return shutil.which("claude") is not None


def claude_executable_path() -> Optional[str]:
    return shutil.which("claude")


# ---------------------------------------------------------------------------
# Command construction (centralised so users can adapt flags)
# ---------------------------------------------------------------------------


def _build_claude_command(
    prompt: str,
    max_turns: Optional[int] = None,
) -> List[str]:
    """Construct the argv list used to invoke the local Claude Code CLI.

    The flags below match the public Claude Code CLI as of mid-2025.
    If your local build differs, edit this function only.
    """
    cmd: List[str] = ["claude", "-p", "--output-format", "json"]
    # Restrict the agent to the safe editing tools. We intentionally do
    # not include WebFetch / network tools.
    cmd.extend(["--tools", "Read,Write,Edit,Bash,Glob,Grep"])
    if max_turns is not None and max_turns > 0:
        cmd.extend(["--max-turns", str(int(max_turns))])
    cmd.append(prompt)
    return cmd


# ---------------------------------------------------------------------------
# Subprocess execution
# ---------------------------------------------------------------------------


def _redact_secrets(text: str) -> str:
    if not text:
        return text
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text


def _run_subprocess(
    cmd: List[str],
    cwd: Path,
    timeout: int,
) -> subprocess.CompletedProcess:
    """Run the command and capture output. No shell, list argv only."""
    env = {
        k: v
        for k, v in os.environ.items()
        # Strip obvious secrets from the spawned env as a defense in
        # depth. The agent does not need these to do its job.
        if k not in {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MINIMAX_API_KEY", "MINIMAX_AUTH_TOKEN"}
    }
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_claude_code_on_project(
    project_dir: str,
    auto_run: bool = False,
    max_turns: Optional[int] = None,
    timeout: int = DEFAULT_TIMEOUT_SEC,
) -> ClaudeCodeRunResult:
    """Prepare the prompt, and (optionally) invoke the local Claude Code CLI.

    Parameters
    ----------
    project_dir:
        Path to a generated Paper2Code project directory.
    auto_run:
        If False (default), only write the prompt file and return.
        If True, attempt to invoke the local `claude` CLI.
    max_turns:
        Optional cap on the agent's turn count, forwarded to the CLI.
    timeout:
        Subprocess timeout in seconds (default 20 min).
    """
    p = Path(project_dir)
    if not p.exists() or not p.is_dir():
        return ClaudeCodeRunResult(
            project_dir=str(project_dir),
            prompt_path="",
            executed=False,
            success=False,
            command=[],
            message=f"project_dir does not exist or is not a directory: {project_dir}",
        )

    try:
        prompt_path = write_claude_code_prompt(str(p))
    except Exception as exc:
        return ClaudeCodeRunResult(
            project_dir=str(p),
            prompt_path="",
            executed=False,
            success=False,
            command=[],
            message=f"failed to write prompt: {exc}",
        )

    if not auto_run:
        return ClaudeCodeRunResult(
            project_dir=str(p),
            prompt_path=prompt_path,
            executed=False,
            success=False,
            command=[],
            message=(
                "Prompt prepared. Copy it into Claude Code, or call "
                "/claude-code/run with auto_run=true to invoke the CLI."
            ),
        )

    if not is_claude_available():
        return ClaudeCodeRunResult(
            project_dir=str(p),
            prompt_path=prompt_path,
            executed=False,
            success=False,
            command=[],
            message=(
                "auto_run=true but the 'claude' CLI was not found on PATH. "
                "Install Claude Code (https://docs.claude.com/claude-code) "
                "or run the prompt manually from "
                f"{prompt_path}."
            ),
        )

    prompt_text = Path(prompt_path).read_text(encoding="utf-8")
    cmd = _build_claude_command(prompt_text, max_turns=max_turns)

    try:
        completed = _run_subprocess(cmd, cwd=p, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        log_path = _write_log(
            p,
            cmd=cmd,
            stdout=_redact_secrets((exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
            stderr=f"[TIMEOUT after {timeout}s]",
            exit_code=None,
            note="Claude Code CLI timed out.",
        )
        return ClaudeCodeRunResult(
            project_dir=str(p),
            prompt_path=prompt_path,
            log_path=log_path,
            executed=True,
            success=False,
            command=cmd,
            message=f"Claude Code timed out after {timeout}s. See {log_path}.",
        )
    except FileNotFoundError as exc:
        return ClaudeCodeRunResult(
            project_dir=str(p),
            prompt_path=prompt_path,
            executed=False,
            success=False,
            command=cmd,
            message=f"could not launch 'claude': {exc}",
        )

    log_path = _write_log(
        p,
        cmd=cmd,
        stdout=_redact_secrets(completed.stdout or ""),
        stderr=_redact_secrets(completed.stderr or ""),
        exit_code=completed.returncode,
        note="",
    )
    success = completed.returncode == 0
    return ClaudeCodeRunResult(
        project_dir=str(p),
        prompt_path=prompt_path,
        log_path=log_path,
        executed=True,
        success=success,
        command=cmd,
        message=(
            f"Claude Code finished with exit code {completed.returncode}. "
            f"Log: {log_path}"
        ),
    )


def _write_log(
    project_dir: Path,
    cmd: List[str],
    stdout: str,
    stderr: str,
    exit_code: Optional[int],
    note: str = "",
) -> str:
    """Write a Markdown log of the Claude Code invocation. Redacts secrets."""
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).isoformat()
    log_path = project_dir / LOG_FILENAME
    # Cap captured output to keep the log readable.
    cap = 50_000
    stdout_capped = stdout[:cap] + ("\n...[truncated]...\n" if len(stdout) > cap else "")
    stderr_capped = stderr[:cap] + ("\n...[truncated]...\n" if len(stderr) > cap else "")

    parts: List[str] = []
    parts.append("# Claude Code Run Log\n")
    parts.append("_Auto-generated by `paper2code-agent.claude_code_runner`._\n")
    parts.append(f"- timestamp: {ts}\n")
    parts.append(f"- cwd: {project_dir}\n")
    parts.append(f"- executed: True\n")
    parts.append(f"- exit_code: {exit_code}\n")
    if note:
        parts.append(f"- note: {note}\n")
    parts.append("\n## Command\n\n```\n")
    # Render the argv list as a single line so it is shell-pasteable.
    parts.append(" ".join(_safe_for_log(a) for a in cmd))
    parts.append("\n```\n")
    parts.append("\n## stdout\n\n```\n")
    parts.append(stdout_capped)
    parts.append("```\n")
    parts.append("\n## stderr\n\n```\n")
    parts.append(stderr_capped)
    parts.append("```\n")
    log_path.write_text("".join(parts), encoding="utf-8")
    return str(log_path)


def _safe_for_log(arg: str) -> str:
    """Redact secrets inside an argv element so logs stay clean."""
    return _redact_secrets(arg)
