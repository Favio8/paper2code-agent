"""arXiv ID / URL parsing and PDF download with caching.

The fetcher is intentionally narrow: it only talks to
``arxiv.org`` / ``export.arxiv.org`` and only emits ``.pdf`` requests.
No HTML scraping, no external link following, no shell-outs.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Tuple

import httpx


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALLOWED_DOWNLOAD_HOSTS = {"arxiv.org", "export.arxiv.org"}
DEFAULT_CACHE_DIRNAME = Path(".cache") / "arxiv"
USER_AGENT = "Paper2Code-Agent/0.1 (+https://github.com/local/paper2code-agent)"
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_MAX_BYTES = 20 * 1024 * 1024  # 20 MiB
MIN_PDF_BYTES = 1024  # anything smaller is almost certainly an error page
PDF_MAGIC = b"%PDF"


# Modern arXiv IDs: YYMM.NNNNN, optionally with a version suffix (v1, v2, ...).
# We accept up to 5 digits in the new-style id and 4 in the version (v1234 is
# legal in arXiv spec, although rare in practice).
_MODERN_ID_RE = re.compile(
    r"^(?P<id>\d{4}\.\d{4,5})(?:v(?P<ver>\d{1,4}))?$",
    re.IGNORECASE,
)

# Old-style arXiv IDs: archive/YYMMNNN, e.g. cs/9901001, math.GT/0309136.
# The spec allows alphanum archive names; we accept the common shape
# ``[A-Za-z][A-Za-z0-9._-]{0,15}/YYMMNNN`` plus an optional version.
_OLD_ID_RE = re.compile(
    r"^(?P<archive>[A-Za-z][A-Za-z0-9._-]{0,15})/(?P<id>\d{7})(?:v(?P<ver>\d{1,4}))?$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ArxivError(ValueError):
    """Base class for arXiv input / download problems."""


class ArxivInputError(ArxivError):
    """The user input could not be interpreted as an arXiv id / URL."""


class ArxivDownloadError(RuntimeError):
    """The download failed (HTTP error, oversized, bad bytes, etc.)."""


# ---------------------------------------------------------------------------
# ID normalization
# ---------------------------------------------------------------------------


def _strip_url_prefix(value: str) -> str:
    """Remove ``arXiv:`` / ``arxiv:`` prefix and any URL wrapping."""
    s = value.strip()
    # Lowercase-host URL handling is case-insensitive on the scheme / host.
    low = s.lower()
    for prefix in (
        "arxiv:",
        "arXiv:",
    ):
        if s.startswith(prefix):
            s = s[len(prefix):]
            low = s.lower()
            break

    if low.startswith("http://") or low.startswith("https://"):
        try:
            from urllib.parse import urlparse

            parsed = urlparse(s)
        except Exception as exc:
            raise ArxivInputError(f"Could not parse URL: {value!r}") from exc
        host = (parsed.netloc or "").lower()
        if host not in ALLOWED_DOWNLOAD_HOSTS:
            raise ArxivInputError(
                f"Refusing non-arXiv host: {host!r}. "
                f"Allowed hosts: {sorted(ALLOWED_DOWNLOAD_HOSTS)}"
            )
        # Path is like /abs/2310.06825, /pdf/2310.06825, /pdf/2310.06825.pdf,
        # /abs/cs/9901001 (old-style id spans two path segments).
        parts = [p for p in parsed.path.split("/") if p]
        if not parts:
            raise ArxivInputError(f"Empty arXiv path in URL: {value!r}")
        if len(parts) >= 2 and _OLD_ID_RE.match(f"{parts[-2]}/{parts[-1]}"):
            return f"{parts[-2]}/{parts[-1]}"
        return parts[-1]

    return s


def _validate_id(arxiv_id: str) -> str:
    """Make sure the (already-stripped) string is a real arXiv id."""
    s = arxiv_id.strip()
    if not s:
        raise ArxivInputError("Empty arXiv id")
    if "\x00" in s or "\n" in s or "\r" in s:
        raise ArxivInputError(f"Invalid characters in arXiv id: {arxiv_id!r}")
    # Reject obvious path traversal
    if ".." in s or s.startswith("/") or s.startswith("\\"):
        raise ArxivInputError(f"Suspicious arXiv id (path traversal?): {arxiv_id!r}")

    if _MODERN_ID_RE.match(s):
        return s.lower()
    if _OLD_ID_RE.match(s):
        # Normalize: lowercase archive, keep digits, drop extra whitespace.
        return s

    raise ArxivInputError(
        f"Not a valid arXiv id: {arxiv_id!r}. "
        "Expected something like '2310.06825', 'arXiv:cs/9901001', or "
        "'https://arxiv.org/abs/2310.06825'."
    )


def normalize_arxiv_id(value: str) -> str:
    """Return a normalized arXiv id (e.g. ``2310.06825`` or ``cs/9901001``).

    Accepts: bare id, ``arXiv:`` prefix, full ``arxiv.org`` /
    ``export.arxiv.org`` URLs (both ``/abs/`` and ``/pdf/`` forms), with or
    without ``.pdf`` suffix and version suffix.

    Raises ``ArxivInputError`` for anything that does not look like an
    arXiv id / URL, including non-arXiv hosts and path-traversal attempts.
    """
    if value is None:
        raise ArxivInputError("arxiv_input is required")
    if not isinstance(value, str):
        raise ArxivInputError(f"arxiv_input must be a string, got {type(value).__name__}")
    stripped = _strip_url_prefix(value)
    # Some URL forms leave ".pdf" behind; some users type it directly.
    if stripped.lower().endswith(".pdf"):
        stripped = stripped[: -len(".pdf")]
    # Also strip a trailing "/"
    stripped = stripped.strip("/")
    return _validate_id(stripped)


# ---------------------------------------------------------------------------
# URL construction
# ---------------------------------------------------------------------------


def build_arxiv_pdf_url(arxiv_id: str) -> str:
    """Build the canonical arXiv PDF URL for ``arxiv_id``.

    Raises ``ArxivInputError`` if the id is malformed.
    """
    nid = normalize_arxiv_id(arxiv_id)
    return f"https://arxiv.org/pdf/{nid}.pdf"


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def get_arxiv_cache_dir() -> Path:
    """Return the on-disk cache directory (created on first use)."""
    override = os.environ.get("PAPER2CODE_ARXIV_CACHE_DIR")
    base = Path(override) if override else Path(DEFAULT_CACHE_DIRNAME)
    base.mkdir(parents=True, exist_ok=True)
    return base


def _safe_cache_filename(arxiv_id: str) -> str:
    """Turn an arXiv id into a safe flat filename."""
    nid = normalize_arxiv_id(arxiv_id)
    # Old ids contain '/'; flatten so we get a single file name.
    flat = nid.replace("/", "_")
    return f"{flat}.pdf"


def get_cached_pdf_path(arxiv_id: str) -> Path:
    """Return the cache path for ``arxiv_id`` without touching the disk.

    Raises ``ArxivInputError`` for malformed ids and refuses to produce
    a path that escapes the cache directory.
    """
    nid = normalize_arxiv_id(arxiv_id)
    cache = get_arxiv_cache_dir()
    target = (cache / _safe_cache_filename(nid)).resolve()
    try:
        target.relative_to(cache.resolve())
    except ValueError as exc:  # pragma: no cover - defensive
        raise ArxivInputError(f"Cache path escapes cache dir for id: {nid!r}") from exc
    return target


# ---------------------------------------------------------------------------
# PDF validation
# ---------------------------------------------------------------------------


def is_valid_pdf_bytes(content: bytes, min_size: int = MIN_PDF_BYTES) -> bool:
    """Return True if ``content`` looks like a real PDF payload."""
    if not content or len(content) < min_size:
        return False
    # Some servers prepend whitespace or BOM; search the first ~4KB.
    head = content[:4096]
    return PDF_MAGIC in head


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def _make_client(timeout: float) -> httpx.Client:
    """Build the HTTP client. Factored out so tests can monkeypatch the call."""
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*;q=0.1"},
    )


def _check_size_headers(response: httpx.Response, max_bytes: int) -> None:
    cl = response.headers.get("Content-Length")
    if cl is not None:
        try:
            size = int(cl)
        except ValueError:
            return
        if size > max_bytes:
            raise ArxivDownloadError(
                f"Refusing to download: Content-Length {size} bytes exceeds "
                f"max_bytes={max_bytes}. Pass a smaller max_bytes or set "
                f"PAPER2CODE_ARXIV_CACHE_DIR."
            )


def _validate_host(url: str) -> None:
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ArxivDownloadError(f"Refusing non-http(s) URL: {url!r}")
    host = (parsed.netloc or "").lower()
    if host not in ALLOWED_DOWNLOAD_HOSTS:
        raise ArxivDownloadError(
            f"Refusing non-arXiv host: {host!r}. "
            f"Allowed hosts: {sorted(ALLOWED_DOWNLOAD_HOSTS)}"
        )


def download_arxiv_pdf(
    arxiv_input: str,
    force: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    client: Optional[httpx.Client] = None,
) -> Path:
    """Download (or reuse cached) PDF for ``arxiv_input``.

    Parameters
    ----------
    arxiv_input:
        Bare id, ``arXiv:`` prefixed, or full arXiv URL.
    force:
        Re-download even if a cached copy exists.
    max_bytes:
        Hard cap on response size; protects against oversized or hostile
        responses.
    timeout:
        Per-request timeout in seconds.
    client:
        Optional pre-built ``httpx.Client`` (handy for tests). When None,
        a fresh client is created.

    Returns
    -------
    pathlib.Path
        Absolute path to the cached PDF.

    Raises
    ------
    ArxivInputError
        If the input is malformed.
    ArxivDownloadError
        On any HTTP / size / magic-byte / network failure.
    """
    arxiv_id = normalize_arxiv_id(arxiv_input)
    target = get_cached_pdf_path(arxiv_id)

    if target.is_file() and not force:
        return target

    url = build_arxiv_pdf_url(arxiv_id)
    _validate_host(url)

    owns_client = client is None
    client = client or _make_client(timeout=timeout)
    try:
        try:
            response = client.get(url)
        except httpx.HTTPError as exc:
            raise ArxivDownloadError(f"Network error downloading {url}: {exc}") from exc

        if response.status_code != 200:
            raise ArxivDownloadError(
                f"arXiv returned HTTP {response.status_code} for {arxiv_id!r}"
            )

        _check_size_headers(response, max_bytes)

        # Stream the body and stop if it grows past max_bytes.
        buf = bytearray()
        for chunk in response.iter_bytes(chunk_size=64 * 1024):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ArxivDownloadError(
                    f"Refusing to download: response exceeded max_bytes={max_bytes}"
                )
        content = bytes(buf)
    finally:
        if owns_client:
            client.close()

    if not is_valid_pdf_bytes(content):
        raise ArxivDownloadError(
            f"Downloaded payload for {arxiv_id!r} is not a valid PDF "
            f"(size={len(content)} bytes)."
        )

    # Atomic write: stage next to target, then rename.
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        tmp.write_bytes(content)
        os.replace(tmp, target)
    except Exception:
        # Best-effort cleanup of the partial file.
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        raise
    return target
