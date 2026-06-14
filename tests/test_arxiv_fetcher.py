"""Tests for app.arxiv_fetcher.

No real network. We monkeypatch ``arxiv_fetcher.httpx.Client`` so the
fetcher sees a fake response stream.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable
from unittest.mock import MagicMock

import pytest

from app import arxiv_fetcher as af
from app.arxiv_fetcher import (
    DEFAULT_MAX_BYTES,
    MIN_PDF_BYTES,
    PDF_MAGIC,
    ArxivDownloadError,
    ArxivInputError,
    build_arxiv_pdf_url,
    download_arxiv_pdf,
    get_arxiv_cache_dir,
    get_cached_pdf_path,
    is_valid_pdf_bytes,
    normalize_arxiv_id,
)


# ---------------------------------------------------------------------------
# normalize_arxiv_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2310.06825", "2310.06825"),
        ("2310.06825v1", "2310.06825v1"),
        ("arXiv:2310.06825", "2310.06825"),
        ("arxiv:2310.06825v1", "2310.06825v1"),
        ("https://arxiv.org/abs/2310.06825", "2310.06825"),
        ("https://arxiv.org/pdf/2310.06825", "2310.06825"),
        ("https://arxiv.org/pdf/2310.06825.pdf", "2310.06825"),
        ("https://arxiv.org/abs/2310.06825v1", "2310.06825v1"),
        ("https://export.arxiv.org/abs/2310.06825v1", "2310.06825v1"),
        ("cs/9901001", "cs/9901001"),
        ("arXiv:cs/9901001", "cs/9901001"),
        ("https://arxiv.org/abs/cs/9901001", "cs/9901001"),
    ],
)
def test_normalize_arxiv_id_valid(raw: str, expected: str):
    assert normalize_arxiv_id(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "https://example.com/abs/2310.06825",
        "2310.06825v999999",  # version too long
        "../../../etc/passwd",
        "..\\windows\\system32",
        "/etc/passwd",
        "  ../oops  ",
        None,  # type: ignore[arg-type]
    ],
)
def test_normalize_arxiv_id_rejects_bad(bad):
    if bad is None:
        with pytest.raises(ArxivInputError):
            normalize_arxiv_id(bad)
        return
    # Strip the same way the function does and check.
    with pytest.raises(ArxivInputError):
        normalize_arxiv_id(bad)


def test_normalize_arxiv_id_http_scheme_allowed_but_validated():
    # http://arxiv.org is technically a different host policy, but our
    # parser will still pass it through _strip_url_prefix; download is
    # where we enforce https. Just make sure normalize does not crash.
    # (It currently allows http because URL parsing succeeds.)
    nid = normalize_arxiv_id("http://arxiv.org/abs/2310.06825")
    assert nid == "2310.06825"


def test_normalize_arxiv_id_rejects_path_traversal():
    for raw in ("../2310.06825", "foo/../bar", "..\\2310.06825"):
        with pytest.raises(ArxivInputError):
            normalize_arxiv_id(raw)


# ---------------------------------------------------------------------------
# build_arxiv_pdf_url
# ---------------------------------------------------------------------------


def test_build_arxiv_pdf_url_basic():
    assert build_arxiv_pdf_url("2310.06825") == "https://arxiv.org/pdf/2310.06825.pdf"


def test_build_arxiv_pdf_url_strips_pdf_suffix():
    assert build_arxiv_pdf_url("2310.06825.pdf") == "https://arxiv.org/pdf/2310.06825.pdf"


def test_build_arxiv_pdf_url_old_style():
    assert build_arxiv_pdf_url("cs/9901001") == "https://arxiv.org/pdf/cs/9901001.pdf"


def test_build_arxiv_pdf_url_invalid_raises():
    with pytest.raises(ArxivInputError):
        build_arxiv_pdf_url("not-an-id")


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def test_get_arxiv_cache_dir_uses_env(monkeypatch, tmp_path: Path):
    target = tmp_path / "my_cache"
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(target))
    d = get_arxiv_cache_dir()
    assert d == target
    assert d.is_dir()


def test_get_cached_pdf_path_modern(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    p = get_cached_pdf_path("2310.06825")
    assert p == (tmp_path / "2310.06825.pdf").resolve()
    assert str(p).startswith(str(tmp_path.resolve()))


def test_get_cached_pdf_path_old_style_flattens(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    p = get_cached_pdf_path("cs/9901001")
    # Slash gets flattened to underscore.
    assert p == (tmp_path / "cs_9901001.pdf").resolve()


def test_get_cached_pdf_path_rejects_traversal(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    with pytest.raises(ArxivInputError):
        get_cached_pdf_path("../escape")


# ---------------------------------------------------------------------------
# is_valid_pdf_bytes
# ---------------------------------------------------------------------------


def test_is_valid_pdf_bytes_happy():
    payload = b"%PDF-1.4\n" + b"%filler\n" * 200
    assert is_valid_pdf_bytes(payload) is True


def test_is_valid_pdf_bytes_html():
    payload = b"<html><body>nope</body></html>" * 50
    assert is_valid_pdf_bytes(payload) is False


def test_is_valid_pdf_bytes_too_short():
    assert is_valid_pdf_bytes(b"%PDF") is False
    assert is_valid_pdf_bytes(b"") is False


def test_is_valid_pdf_bytes_with_leading_garbage():
    # Some servers prepend whitespace; magic check looks in the first 4KB.
    payload = b"\x00\x00\x00" + b"%PDF-1.7\n" + b"x" * 2000
    assert is_valid_pdf_bytes(payload) is True


# ---------------------------------------------------------------------------
# download helpers for monkeypatched HTTP
# ---------------------------------------------------------------------------


def _fake_response(
    status_code: int = 200,
    content: bytes = b"",
    content_length: int | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    if content_length is not None:
        resp.headers["Content-Length"] = str(content_length)
    # iter_bytes yields chunks until exhausted.
    chunks: list[bytes] = [content] if content else [b""]

    def _iter(chunk_size: int = 65536) -> Iterable[bytes]:
        out = b""
        for c in chunks:
            out += c
            if len(out) >= chunk_size:
                yield out[:chunk_size]
                out = out[chunk_size:]
        if out:
            yield out

    resp.iter_bytes = MagicMock(side_effect=lambda chunk_size=65536: _iter(chunk_size))
    return resp


def _make_pdf_bytes(n: int = 4096) -> bytes:
    """Build a payload large enough that is_valid_pdf_bytes is happy."""
    return PDF_MAGIC + b"\n" + (b"% filler line\n" * (n // 14))


def _patch_client(monkeypatch, response: MagicMock, raises: Exception | None = None) -> MagicMock:
    """Replace ``arxiv_fetcher.httpx.Client`` so it returns a fake client."""
    fake_client = MagicMock()
    if raises is not None:
        fake_client.get.side_effect = raises
    else:
        fake_client.get.return_value = response
    fake_client.close = MagicMock()
    fake_ctor = MagicMock(return_value=fake_client)
    monkeypatch.setattr(af.httpx, "Client", fake_ctor)
    return fake_client


# ---------------------------------------------------------------------------
# download_arxiv_pdf
# ---------------------------------------------------------------------------


def test_download_uses_cache_when_present(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    cache_path = tmp_path / "2310.06825.pdf"
    cache_path.write_bytes(_make_pdf_bytes())
    spawn = MagicMock()
    monkeypatch.setattr(af, "_make_client", spawn)
    out = download_arxiv_pdf("2310.06825")
    assert out == cache_path
    spawn.assert_not_called()


def test_download_200_writes_cache(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    payload = _make_pdf_bytes()
    resp = _fake_response(200, payload, content_length=len(payload))
    _patch_client(monkeypatch, resp)
    out = download_arxiv_pdf("2310.06825")
    assert out == (tmp_path / "2310.06825.pdf").resolve()
    assert out.is_file()
    assert out.read_bytes()[:4] == PDF_MAGIC


def test_download_404_raises(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    _patch_client(monkeypatch, _fake_response(404))
    with pytest.raises(ArxivDownloadError) as exc:
        download_arxiv_pdf("2310.06825")
    assert "404" in str(exc.value)


def test_download_content_length_too_big(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    _patch_client(
        monkeypatch,
        _fake_response(200, _make_pdf_bytes(), content_length=DEFAULT_MAX_BYTES + 1),
    )
    with pytest.raises(ArxivDownloadError) as exc:
        download_arxiv_pdf("2310.06825", max_bytes=DEFAULT_MAX_BYTES)
    assert "Content-Length" in str(exc.value)


def test_download_actual_size_too_big(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    # No Content-Length, but the payload itself exceeds max_bytes.
    big_payload = b"%PDF-1.4\n" + b"x" * (MIN_PDF_BYTES + 10)
    resp = _fake_response(200, big_payload, content_length=None)
    _patch_client(monkeypatch, resp)
    with pytest.raises(ArxivDownloadError) as exc:
        download_arxiv_pdf("2310.06825", max_bytes=MIN_PDF_BYTES + 5)
    assert "exceeded" in str(exc.value).lower()


def test_download_non_pdf_content_rejected(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    html = b"<html>oops</html>" + b" " * 2000
    resp = _fake_response(200, html, content_length=len(html))
    _patch_client(monkeypatch, resp)
    with pytest.raises(ArxivDownloadError) as exc:
        download_arxiv_pdf("2310.06825")
    assert "not a valid pdf" in str(exc.value).lower()


def test_download_network_error(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    import httpx

    _patch_client(monkeypatch, _fake_response(200), raises=httpx.ConnectError("boom"))
    with pytest.raises(ArxivDownloadError) as exc:
        download_arxiv_pdf("2310.06825")
    assert "network error" in str(exc.value).lower()


def test_download_force_redownloads(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    cache_path = tmp_path / "2310.06825.pdf"
    cache_path.write_bytes(b"%PDF-1.4\n" + b"old" * 200)
    payload = _make_pdf_bytes()
    resp = _fake_response(200, payload, content_length=len(payload))
    _patch_client(monkeypatch, resp)
    out = download_arxiv_pdf("2310.06825", force=True)
    assert out == cache_path.resolve()
    assert out.read_bytes()[:4] == PDF_MAGIC
    # Content changed
    assert b"old" not in out.read_bytes()


def test_download_invalid_input_raises(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    with pytest.raises(ArxivInputError):
        download_arxiv_pdf("not-an-arxiv-id")
