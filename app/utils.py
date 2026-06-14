"""Small filesystem / path / string helpers used across the project."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


def safe_project_name(name: str) -> str:
    """Turn a free-form string into a safe directory name.

    Keeps ascii letters, digits, dash and underscore. Replaces runs of
    invalid characters with a single underscore. Falls back to
    'reproduction' when the result is empty.
    """
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip())
    cleaned = cleaned.strip("_").lower()
    return cleaned or "reproduction"


def ensure_dir(path: str | Path) -> Path:
    """Create the directory if it does not exist and return it as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_files(root: str | Path) -> list[str]:
    """Return sorted relative POSIX file paths under ``root`` (recursively)."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file())


def truncate(text: str, max_chars: int = 4000) -> str:
    """Truncate text to roughly ``max_chars`` characters, preserving both ends."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n\n...[truncated]...\n\n" + text[-tail:]


def first_non_empty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""
