"""Smoke tests for the FastAPI app.

We do not start a real uvicorn server. We exercise the FastAPI
``app`` object directly with ``fastapi.testclient.TestClient`` and
monkeypatch the arXiv fetcher so no network is touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest


fastapi_testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app import arxiv_fetcher as af  # noqa: E402


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# Route registration
# ---------------------------------------------------------------------------


def test_arxiv_routes_registered(client: TestClient):
    paths = {r.path for r in app.routes}
    assert "/arxiv/download" in paths
    assert "/arxiv-to-code" in paths


def test_root_lists_arxiv_endpoints(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert "POST /arxiv/download" in body["endpoints"]
    assert "POST /arxiv-to-code" in body["endpoints"]


# ---------------------------------------------------------------------------
# /arxiv/download with monkeypatched download
# ---------------------------------------------------------------------------


def test_arxiv_download_happy(monkeypatch, client: TestClient, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    fake_path = tmp_path / "2310.06825.pdf"
    # Intentionally do NOT pre-populate so the response should say
    # cached=False / "downloaded".
    assert not fake_path.exists()

    # Patch on app.main so the route sees the stub.
    from app import main as app_main

    monkeypatch.setattr(app_main, "download_arxiv_pdf", lambda *a, **kw: fake_path)
    r = client.post(
        "/arxiv/download",
        json={"arxiv_input": "https://arxiv.org/abs/2310.06825", "force_download": False},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["arxiv_id"] == "2310.06825"
    assert body["pdf_path"] == str(fake_path.resolve())
    assert body["cached"] is False
    assert body["message"] == "downloaded"


def test_arxiv_download_cached(monkeypatch, client: TestClient, tmp_path: Path):
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    cached = tmp_path / "2310.06825.pdf"
    cached.write_bytes(b"%PDF-1.4\n" + b"x" * 2000)
    from app import main as app_main

    monkeypatch.setattr(app_main, "download_arxiv_pdf", lambda *a, **kw: cached)
    r = client.post(
        "/arxiv/download",
        json={"arxiv_input": "2310.06825"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cached"] is True
    assert body["message"] == "served from cache"


def test_arxiv_download_bad_input_returns_400(client: TestClient):
    r = client.post(
        "/arxiv/download",
        json={"arxiv_input": "https://example.com/abs/2310.06825"},
    )
    assert r.status_code == 400
    assert "arxiv" in r.json()["detail"].lower()


def test_arxiv_download_download_error_returns_502(monkeypatch, client: TestClient):
    from app import main as app_main

    def _boom(*a, **kw):
        raise af.ArxivDownloadError("HTTP 503")

    monkeypatch.setattr(app_main, "download_arxiv_pdf", _boom)
    r = client.post(
        "/arxiv/download",
        json={"arxiv_input": "2310.06825"},
    )
    assert r.status_code == 502
    assert "503" in r.json()["detail"]


# ---------------------------------------------------------------------------
# /arxiv-to-code with monkeypatched everything
# ---------------------------------------------------------------------------


def test_arxiv_to_code_end_to_end(monkeypatch, client: TestClient, tmp_path: Path):
    from app.schemas import GeneratedProjectInfo, PaperInfo

    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(tmp_path))
    fake_pdf = tmp_path / "2310.06825.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n" + b"x" * 2000)
    monkeypatch.setattr(af, "download_arxiv_pdf", lambda *a, **kw: fake_pdf)

    # Real PDF parsing would call fitz; monkeypatch extract_text_from_pdf
    # in app.main to return a small synthetic text.
    from app import main as app_main

    monkeypatch.setattr(
        app_main, "extract_text_from_pdf", lambda *a, **kw: "TextCNN for Sentence Classification. abstract. We evaluate on MR and SST."
    )

    fake_project = GeneratedProjectInfo(
        project_name="textcnn_reproduction",
        output_dir=str(tmp_path / "textcnn_reproduction"),
        files_created=["README.md"],
        smoke_test_command="pytest tests/test_smoke.py",
        report_path=str(tmp_path / "textcnn_reproduction" / "reproduction_report.md"),
    )
    monkeypatch.setattr(app_main, "generate_pytorch_project", lambda *a, **kw: fake_project)
    monkeypatch.setattr(
        app_main,
        "write_reproduction_report",
        lambda *a, **kw: str(fake_project.report_path),
    )

    r = client.post(
        "/arxiv-to-code",
        json={"arxiv_input": "arXiv:2310.06825v1"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["arxiv_id"] == "2310.06825v1"
    assert body["paper_info"]["model_name"] == "TextCNN"
    assert body["project_info"]["project_name"] == "textcnn_reproduction"
    assert any("report saved" in w for w in body["warnings"])
    assert any("/claude-code/prepare" in w for w in body["warnings"])


def test_arxiv_to_code_invalid_input_returns_400(client: TestClient):
    r = client.post(
        "/arxiv-to-code",
        json={"arxiv_input": "not a real id"},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Section-aware routes
# ---------------------------------------------------------------------------


def test_section_routes_registered(client: TestClient):
    paths = {r.path for r in app.routes}
    assert "/parse-paper-document" in paths


def test_root_lists_parse_paper_document(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert "POST /parse-paper-document" in body["endpoints"]


def _build_minimal_pdf(tmp_path: Path) -> Path:
    """Build a tiny but real PDF for upload tests."""
    import fitz

    p = tmp_path / "doc.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(
        fitz.Rect(50, 50, 550, 800),
        "TextCNN for Sentence Classification\n\n"
        "Abstract\n\n"
        "We present a CNN model for text classification.\n\n"
        "Experiments\n\n"
        "Adam optimizer, learning rate 1e-3, batch size 64 for 20 epochs.\n",
        fontsize=11,
        fontname="helv",
    )
    doc.save(str(p))
    doc.close()
    return p


def test_parse_paper_document_endpoint(client: TestClient, tmp_path: Path):
    pdf = _build_minimal_pdf(tmp_path)
    with pdf.open("rb") as f:
        r = client.post(
            "/parse-paper-document",
            files={"file": ("doc.pdf", f, "application/pdf")},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "paper_document" in body
    doc = body["paper_document"]
    assert doc["raw_text"]
    # Title or at least the first non-empty line was extracted.
    assert doc.get("title") is not None
    # Sections are a list; the fixture has Abstract + Experiments.
    names = {s["name"] for s in doc["sections"]}
    assert "Abstract" in names
    assert "Experiments" in names


def test_parse_paper_sections_query(client: TestClient, tmp_path: Path):
    pdf = _build_minimal_pdf(tmp_path)
    with pdf.open("rb") as f:
        r = client.post(
            "/parse-paper",
            params={"sections": "true"},
            files={"file": ("doc.pdf", f, "application/pdf")},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    # New shape: includes paper_info + document_summary
    assert "paper_info" in body
    assert "document_summary" in body
    assert body["document_summary"]["parser_mode"] == "section-aware"
    # Hyperparameters parsed from the experiment sentence.
    hps = body["document_summary"]
    # We expect at least the optimizer to be present in the candidate list
    # (driven by the section-aware parse path).
    assert hps["hyperparameter_count"] >= 1
    assert hps["section_names"]  # at least one section


def test_paper_to_code_sections_query(client: TestClient, tmp_path: Path):
    from app.schemas import GeneratedProjectInfo

    from app import main as app_main

    fake_project = GeneratedProjectInfo(
        project_name="textcnn_reproduction",
        output_dir=str(tmp_path / "textcnn_reproduction"),
        files_created=["README.md"],
        smoke_test_command="pytest tests/test_smoke.py",
        report_path=str(tmp_path / "textcnn_reproduction" / "reproduction_report.md"),
    )
    monkeypatch_get = pytest.MonkeyPatch()

    def _noop(*a, **kw):
        return fake_project

    monkeypatch_get.setattr(app_main, "generate_pytorch_project", _noop)
    monkeypatch_get.setattr(
        app_main, "write_reproduction_report", lambda *a, **kw: str(fake_project.report_path)
    )

    try:
        pdf = _build_minimal_pdf(tmp_path)
        with pdf.open("rb") as f:
            r = client.post(
                "/paper-to-code",
                params={"sections": "true"},
                files={"file": ("doc.pdf", f, "application/pdf")},
            )
        assert r.status_code == 200, r.text
        body = r.json()
        assert "document_summary" in body
        assert body["document_summary"]["parser_mode"] == "section-aware"
        assert "paper_info" in body
        assert "project_info" in body
    finally:
        monkeypatch_get.undo()


def test_arxiv_to_code_sections_query(monkeypatch, client: TestClient, tmp_path: Path):
    from app.schemas import GeneratedProjectInfo

    from app import main as app_main

    # Use an isolated cache dir for this test so the section-aware
    # parser sees a freshly-built, real PDF.
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("PAPER2CODE_ARXIV_CACHE_DIR", str(cache_dir))
    fake_pdf = _build_minimal_pdf(cache_dir)
    # Rename so the path the endpoint sees is `<cache>/2310.06825.pdf`.
    target = cache_dir / "2310.06825.pdf"
    target.write_bytes(fake_pdf.read_bytes())
    monkeypatch.setattr(app_main, "download_arxiv_pdf", lambda *a, **kw: target)

    fake_project = GeneratedProjectInfo(
        project_name="textcnn_reproduction",
        output_dir=str(tmp_path / "textcnn_reproduction"),
        files_created=["README.md"],
        smoke_test_command="pytest tests/test_smoke.py",
        report_path=str(tmp_path / "textcnn_reproduction" / "reproduction_report.md"),
    )
    monkeypatch.setattr(app_main, "generate_pytorch_project", lambda *a, **kw: fake_project)
    monkeypatch.setattr(
        app_main, "write_reproduction_report", lambda *a, **kw: str(fake_project.report_path)
    )

    r = client.post(
        "/arxiv-to-code",
        params={"sections": "true"},
        json={"arxiv_input": "arXiv:2310.06825v1"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["arxiv_id"] == "2310.06825v1"
    assert "document_summary" in body
    assert body["document_summary"]["parser_mode"] == "section-aware"
    assert "paper_info" in body
    assert "project_info" in body


# ---------------------------------------------------------------------------
# Reproduction evaluation endpoints (Phase 7)
# ---------------------------------------------------------------------------


@pytest.fixture
def _skip_torch_for_api():
    pytest.importorskip("torch")
    pytest.importorskip("pytest")


def _sst2_paper_dict() -> dict:
    return {
        "title": "Convolutional Neural Networks for Sentence Classification",
        "abstract": "A CNN model trained on SST-2.",
        "task_type": "text classification",
        "domain": "nlp",
        "model_name": "TextCNN",
        "model_architecture": "Embedding -> Conv1d -> max-pool -> linear",
        "dataset": ["SST-2"],
        "loss_function": "cross_entropy",
        "metrics": ["accuracy"],
        "optimizer": "adam",
        "key_contributions": ["CNN"],
        "reproduction_assumptions": ["toy"],
        "unsupported_or_unclear_parts": [],
        "batch_size": 4,
        "epochs": 1,
        "learning_rate": 1e-3,
    }


def _generate_real_project(tmp_path: Path) -> Path:
    from app.code_generator import generate_pytorch_project
    from app.schemas import PaperInfo
    from app.report_generator import write_reproduction_report

    paper = PaperInfo(**_sst2_paper_dict())
    project = generate_pytorch_project(paper, output_root=str(tmp_path))
    write_reproduction_report(paper, project)
    return Path(project.output_dir)


def test_evaluate_reproduction_routes_registered(client: TestClient):
    paths = {r.path for r in app.routes}
    assert "/evaluate-reproduction" in paths
    assert "/evaluate-reproduction/latest" in paths


def test_root_lists_evaluation_endpoints(client: TestClient):
    body = client.get("/").json()
    assert "POST /evaluate-reproduction" in body["endpoints"]
    assert "GET /evaluate-reproduction/latest" in body["endpoints"]


def test_evaluate_reproduction_missing_dir(client: TestClient):
    r = client.post(
        "/evaluate-reproduction",
        json={"project_dir": "C:/this/does/not/exist/abc"},
    )
    assert r.status_code == 404


def test_evaluate_reproduction_happy_path(
    client: TestClient, _skip_torch_for_api, tmp_path: Path, monkeypatch
):
    project_dir = _generate_real_project(tmp_path)
    r = client.post(
        "/evaluate-reproduction",
        json={
            "project_dir": str(project_dir),
            "run_tests": True,
            "run_train": False,
            "run_evaluate": False,
            "timeout_seconds": 120,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["project_dir"] == str(project_dir)
    assert body["score"]["grade"] in {"A", "B", "C", "D", "F"}
    assert 0.0 <= body["score"]["total_score"] <= 1.0
    assert len(body["score"]["items"]) == 7
    # Files should have been persisted.
    assert (project_dir / "reproduction_score.json").is_file()
    assert (project_dir / "reproduction_score.md").is_file()


def test_evaluate_reproduction_latest_returns_cached(
    client: TestClient, _skip_torch_for_api, tmp_path: Path
):
    project_dir = _generate_real_project(tmp_path)
    # First call populates the cache.
    r1 = client.post(
        "/evaluate-reproduction",
        json={
            "project_dir": str(project_dir),
            "run_tests": False,
            "run_train": False,
            "run_evaluate": False,
        },
    )
    assert r1.status_code == 200
    # Second call should hit the cache.
    r2 = client.get(
        "/evaluate-reproduction/latest",
        params={"project_dir": str(project_dir)},
    )
    assert r2.status_code == 200
    body = r2.json()
    assert "cached" in body["message"] or "fresh" in body["message"]


def test_evaluate_reproduction_latest_missing_dir(client: TestClient):
    r = client.get(
        "/evaluate-reproduction/latest",
        params={"project_dir": "C:/this/does/not/exist/zzz"},
    )
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# README mentions the reproduction score
# ---------------------------------------------------------------------------


def test_generated_readme_mentions_reproduction_score(tmp_path: Path):
    from app.code_generator import generate_pytorch_project
    from app.schemas import PaperInfo

    paper = PaperInfo(**_sst2_paper_dict())
    project = generate_pytorch_project(paper, output_root=str(tmp_path))
    text = (Path(project.output_dir) / "README.md").read_text(encoding="utf-8")
    assert "Reproduction Quality Evaluation" in text
    assert "reproduction_score" in text
    assert "/evaluate-reproduction" in text

