"""Tests for app.claude_code_runner.

These tests do **not** require the `claude` CLI to be installed; they
monkeypatch everything that would touch the host.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app import claude_code_runner as ccr
from app.claude_code_runner import (
    PROMPT_REL_PATH,
    _build_claude_command,
    build_claude_code_reproduction_prompt,
    is_claude_available,
    run_claude_code_on_project,
    write_claude_code_prompt,
)
from app.schemas import ClaudeCodeRunResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def paper_info_path() -> dict:
    return {
        "title": "A Test Paper",
        "abstract": "abstract",
        "task_type": "text classification",
        "domain": "nlp",
        "model_name": "TextCNN",
        "model_architecture": "Embedding -> Conv1d -> linear",
        "dataset": ["toy"],
        "metrics": ["accuracy"],
        "batch_size": 4,
        "epochs": 1,
        "learning_rate": 1e-3,
    }


@pytest.fixture
def generated_project(tmp_path: Path, paper_info_path: dict) -> Path:
    """Build a minimal 'generated project' with the files the runner expects."""
    import json

    project = tmp_path / "proj"
    project.mkdir()
    (project / "README.md").write_text("# README")
    (project / "reproduction_report.md").write_text("# Report")
    (project / "reproduction_plan.md").write_text("# Plan")
    (project / "paper_info.json").write_text(json.dumps(paper_info_path))
    (project / "configs").mkdir()
    (project / "configs" / "default.yaml").write_text("training:\n  epochs: 1\n")
    (project / "src").mkdir()
    (project / "tests").mkdir()
    return project


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def test_build_prompt_contains_key_constraints(generated_project: Path):
    prompt = build_claude_code_reproduction_prompt(str(generated_project))
    assert isinstance(prompt, str) and len(prompt) > 200
    # Constraints from the spec.
    assert "pytest" in prompt
    assert "train.py" in prompt or "src.train" in prompt
    assert "reproduction_report.md" in prompt
    assert "do **not**" in prompt.lower() or "do not" in prompt.lower()
    # Hard rules.
    for needle in (
        "Do **not** download large datasets",
        "Do **not** access files outside",
        "Do **not** delete user files",
        "Do **not**",
        "claude_code_run_log.md",
    ):
        assert needle in prompt, f"missing constraint: {needle}"


# ---------------------------------------------------------------------------
# Prompt writing
# ---------------------------------------------------------------------------


def test_write_claude_code_prompt_creates_file(generated_project: Path):
    out = write_claude_code_prompt(str(generated_project))
    assert Path(out) == generated_project / PROMPT_REL_PATH
    assert Path(out).is_file()
    assert "pytest" in Path(out).read_text(encoding="utf-8")


def test_write_claude_code_prompt_missing_dir(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        write_claude_code_prompt(str(tmp_path / "does_not_exist"))


# ---------------------------------------------------------------------------
# Capability detection
# ---------------------------------------------------------------------------


def test_is_claude_available_monkeypatch(monkeypatch):
    monkeypatch.setattr(ccr.shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    assert is_claude_available() is True

    monkeypatch.setattr(ccr.shutil, "which", lambda name: None)
    assert is_claude_available() is False


# ---------------------------------------------------------------------------
# auto_run=False
# ---------------------------------------------------------------------------


def test_run_auto_run_false_does_not_spawn(generated_project: Path, monkeypatch):
    spawn = MagicMock()
    monkeypatch.setattr(ccr, "_run_subprocess", spawn)
    result = run_claude_code_on_project(str(generated_project), auto_run=False)
    assert isinstance(result, ClaudeCodeRunResult)
    assert result.executed is False
    assert result.success is False
    assert result.command == []
    assert result.prompt_path and Path(result.prompt_path).is_file()
    spawn.assert_not_called()


# ---------------------------------------------------------------------------
# auto_run=True but no claude
# ---------------------------------------------------------------------------


def test_run_auto_run_true_without_claude(generated_project: Path, monkeypatch):
    monkeypatch.setattr(ccr, "is_claude_available", lambda: False)
    result = run_claude_code_on_project(str(generated_project), auto_run=True)
    assert result.executed is False
    assert result.success is False
    assert "claude" in result.message.lower()
    assert "Prompt" in result.message or "prompt" in result.message


# ---------------------------------------------------------------------------
# auto_run=True with monkeypatched subprocess
# ---------------------------------------------------------------------------


def test_run_auto_run_true_writes_log(monkeypatch, generated_project: Path):
    monkeypatch.setattr(ccr, "is_claude_available", lambda: True)

    completed = subprocess.CompletedProcess(
        args=["claude"],
        returncode=0,
        stdout="hello stdout",
        stderr="hello stderr",
    )
    spawn = MagicMock(return_value=completed)
    monkeypatch.setattr(ccr, "_run_subprocess", spawn)

    result = run_claude_code_on_project(str(generated_project), auto_run=True, max_turns=3)
    assert result.executed is True
    assert result.success is True
    assert result.log_path and Path(result.log_path).is_file()
    # Subprocess was called with a list, no shell.
    args, kwargs = spawn.call_args
    cmd = args[0]
    assert isinstance(cmd, list)
    assert cmd[0] == "claude"
    assert "-p" in cmd
    assert "--output-format" in cmd
    assert "--max-turns" in cmd
    assert "3" in cmd
    assert kwargs.get("shell", False) is False or "shell" not in kwargs
    # Log file contains redacted stdout/stderr.
    log_text = Path(result.log_path).read_text(encoding="utf-8")
    assert "hello stdout" in log_text
    assert "hello stderr" in log_text
    assert "exit_code: 0" in log_text


def test_run_auto_run_true_secrets_redacted(monkeypatch, generated_project: Path):
    monkeypatch.setattr(ccr, "is_claude_available", lambda: True)
    completed = subprocess.CompletedProcess(
        args=["claude"],
        returncode=0,
        stdout="leaked: sk-abcdefghijklmnop1234567890",
        stderr="Bearer abcdefghijklmnop1234567890",
    )
    monkeypatch.setattr(ccr, "_run_subprocess", lambda *a, **kw: completed)
    result = run_claude_code_on_project(str(generated_project), auto_run=True)
    log_text = Path(result.log_path).read_text(encoding="utf-8")
    assert "sk-abcdefghijklmnop1234567890" not in log_text
    assert "Bearer abcdefghijklmnop1234567890" not in log_text
    assert "[REDACTED]" in log_text


# ---------------------------------------------------------------------------
# Missing project dir
# ---------------------------------------------------------------------------


def test_run_missing_project_dir(tmp_path: Path):
    result = run_claude_code_on_project(str(tmp_path / "nope"), auto_run=False)
    assert result.executed is False
    assert result.success is False
    assert "does not exist" in result.message.lower() or "not a directory" in result.message.lower()


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------


def test_build_claude_command_default_and_max_turns():
    cmd = _build_claude_command("hello world")
    assert cmd[0] == "claude"
    assert "-p" in cmd
    assert "--output-format" in cmd
    assert cmd[-1] == "hello world"
    assert "--max-turns" not in cmd

    cmd2 = _build_claude_command("hi", max_turns=5)
    assert "--max-turns" in cmd2
    assert "5" in cmd2
