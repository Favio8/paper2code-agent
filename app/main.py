"""FastAPI backend for the Paper2Code-Agent MVP."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .arxiv_fetcher import (
    ArxivDownloadError,
    ArxivInputError,
    download_arxiv_pdf,
    get_cached_pdf_path,
    normalize_arxiv_id,
)
from .code_generator import generate_pytorch_project
from .claude_code_runner import (
    is_claude_available,
    claude_executable_path,
    run_claude_code_on_project,
    write_claude_code_prompt,
)
from .paper_extractor import (
    extract_paper_info_from_document,
    get_extractor,
)
from .pdf_parser import (
    PDFParseError,
    extract_paper_document_from_pdf,
    extract_text_from_pdf,
)
from .report_generator import write_reproduction_report
from .reproduction_evaluator import evaluate_reproduction_project
from .schemas import (
    ArxivDownloadResult,
    ArxivToCodeRequest,
    ArxivToCodeResponse,
    ArxivToCodeSectionsResponse,
    ClaudeCodeRunRequest,
    ClaudeCodeRunResult,
    DocumentSummary,
    EvaluateReproductionRequest,
    EvaluateReproductionResult,
    GeneratedProjectInfo,
    PaperInfo,
    PaperToCodeResponse,
    PaperToCodeSectionsResponse,
    ParsePaperDocumentResponse,
    ParsePaperResponse,
    ParsePaperSectionsResponse,
    ReproductionScore,
)
from .utils import truncate

app = FastAPI(
    title="Paper2Code-Agent",
    description=(
        "AI paper semi-auto reproduction assistant. Upload a paper PDF and "
        "receive a runnable PyTorch skeleton plus a reproduction report."
    ),
    version="0.1.0",
)


@app.get("/")
def root() -> dict:
    return {
        "name": "Paper2Code-Agent",
        "version": app.version,
        "endpoints": [
            "GET /",
            "POST /parse-paper",
            "POST /parse-paper-document",
            "POST /generate-project",
            "POST /paper-to-code",
            "GET /claude-code/status",
            "POST /claude-code/prepare",
            "POST /claude-code/run",
            "POST /arxiv/download",
            "POST /arxiv-to-code",
            "POST /evaluate-reproduction",
            "GET /evaluate-reproduction/latest",
        ],
        "mvp_scope": "NLP text classification papers (TextCNN / BiLSTM / Transformer).",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _save_upload(upload: UploadFile) -> Path:
    """Save the uploaded file to a temp directory and return its path."""
    suffix = Path(upload.filename or "").suffix.lower() or ".pdf"
    tmp_dir = Path(tempfile.mkdtemp(prefix="paper2code_"))
    tmp_path = tmp_dir / f"upload{suffix}"
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return tmp_path


def _parse_pdf_to_text(pdf_path: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    try:
        text = extract_text_from_pdf(pdf_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PDFParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if len(text) < 200:
        warnings.append(
            f"Extracted text is very short ({len(text)} chars). "
            "The PDF may be image-only or contain only metadata."
        )
    return text, warnings


def _build_document_summary(document) -> DocumentSummary:
    """Build a :class:`DocumentSummary` from a :class:`PaperDocument`."""
    abstract = document.abstract or ""
    return DocumentSummary(
        title=document.title,
        abstract_preview=abstract[:500] if abstract else None,
        section_names=[s.name for s in document.sections],
        table_count=len(document.tables),
        hyperparameter_count=len(document.candidate_hyperparameters),
        parser_mode="section-aware",
        warnings=list(document.warnings),
    )


def _document_summary_to_dict(summary: DocumentSummary, document) -> dict:
    """Materialise a summary dict that the report generator can consume."""
    return {
        "title": summary.title,
        "abstract_preview": summary.abstract_preview,
        "section_names": list(summary.section_names),
        "table_count": summary.table_count,
        "hyperparameters": [
            {
                "name": h.name,
                "value": h.value,
                "confidence": h.confidence,
                "source": h.source,
                "page": h.page,
            }
            for h in document.candidate_hyperparameters
        ],
        "warnings": list(summary.warnings),
    }


def _parse_pdf_to_document(pdf_path: str):
    try:
        return extract_paper_document_from_pdf(pdf_path), []
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PDFParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _dataset_mode_note(paper_info: PaperInfo) -> str:
    """Return a one-line note about the generated project's dataset mode.

    Always says the default is `toy` and reminds the user that real
    datasets must be enabled manually in ``configs/default.yaml``.
    """
    from .dataset_registry import match_dataset_spec

    spec = match_dataset_spec(paper_info.dataset)
    if spec is not None:
        return (
            f"generated project supports optional HuggingFace dataset mode "
            f"(matched: {spec.canonical_name}); default mode is toy; "
            f"edit configs/default.yaml and run `pip install datasets` "
            f"to enable real data"
        )
    return (
        "generated project uses toy dataset by default; "
        "no supported HuggingFace dataset was matched from paper_info"
    )


@app.post("/parse-paper", response_model=None)
async def parse_paper(
    file: UploadFile = File(...),
    extractor: Optional[str] = None,
    sections: bool = False,
) -> object:
    """Parse an uploaded PDF and return a structured PaperInfo.

    With ``sections=true`` the response is wrapped in
    :class:`ParsePaperSectionsResponse` which also includes a
    :class:`DocumentSummary`.
    """
    tmp_path = _save_upload(file)
    try:
        if sections:
            document, warnings = _parse_pdf_to_document(str(tmp_path))
            ext = get_extractor(extractor)
            paper_info: PaperInfo = ext.extract_from_document(document)
            summary = _build_document_summary(document)
            return ParsePaperSectionsResponse(
                paper_info=paper_info,
                text_length=len(document.raw_text or ""),
                document_summary=summary,
                warnings=warnings,
            )
        text, warnings = _parse_pdf_to_text(str(tmp_path))
        ext = get_extractor(extractor)
        paper_info = ext.extract(text)
        return ParsePaperResponse(
            paper_info=paper_info,
            text_length=len(text),
            warnings=warnings,
        )
    finally:
        # Best-effort cleanup of the upload.
        try:
            shutil.rmtree(tmp_path.parent, ignore_errors=True)
        except Exception:
            pass


@app.post("/parse-paper-document", response_model=ParsePaperDocumentResponse)
async def parse_paper_document(file: UploadFile = File(...)) -> ParsePaperDocumentResponse:
    """Return the full :class:`PaperDocument` for a PDF (debugging / inspection)."""
    tmp_path = _save_upload(file)
    try:
        document, _warnings = _parse_pdf_to_document(str(tmp_path))
    finally:
        try:
            shutil.rmtree(tmp_path.parent, ignore_errors=True)
        except Exception:
            pass
    return ParsePaperDocumentResponse(paper_document=document)


@app.post("/generate-project", response_model=GeneratedProjectInfo)
def generate_project(paper_info: PaperInfo) -> GeneratedProjectInfo:
    """Generate a PyTorch project from a PaperInfo JSON body."""
    try:
        project = generate_pytorch_project(paper_info)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate project: {exc}") from exc
    try:
        write_reproduction_report(paper_info, project)
    except Exception as exc:
        # Report failure is non-fatal for the project itself.
        return JSONResponse(
            status_code=201,
            content={
                **project.model_dump(),
                "warning": f"project generated but report write failed: {exc}",
            },
        )
    return project


@app.post("/paper-to-code", response_model=None)
async def paper_to_code(
    file: UploadFile = File(...),
    sections: bool = False,
) -> object:
    """Full pipeline: PDF -> PaperInfo -> PyTorch project -> report.

    With ``sections=true`` the parser uses section-aware extraction and
    the response shape upgrades to
    :class:`PaperToCodeSectionsResponse` (same fields, plus a
    :class:`DocumentSummary`).
    """
    tmp_path = _save_upload(file)
    try:
        if sections:
            document, warnings = _parse_pdf_to_document(str(tmp_path))
            ext = get_extractor()
            paper_info: PaperInfo = ext.extract_from_document(document)
            project = generate_pytorch_project(paper_info)
            summary = _build_document_summary(document)
            report_path = write_reproduction_report(
                paper_info,
                project,
                parser_mode="section-aware",
                document_summary=_document_summary_to_dict(summary, document),
            )
            warnings.append(f"report saved at {report_path}")
            warnings.append(
                "next: call /claude-code/prepare to generate a prompt, or "
                "/claude-code/run with auto_run=true to invoke Claude Code on the project."
            )
            warnings.append(_dataset_mode_note(paper_info))
            return PaperToCodeSectionsResponse(
                paper_info=paper_info,
                project_info=project,
                document_summary=summary,
                warnings=warnings,
            )
        text, warnings = _parse_pdf_to_text(str(tmp_path))
        # Use up to ~12k characters for extraction to stay snappy.
        ext = get_extractor()
        paper_info = ext.extract(truncate(text, max_chars=12000))
        project = generate_pytorch_project(paper_info)
        report_path = write_reproduction_report(paper_info, project)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"paper-to-code failed: {exc}") from exc
    finally:
        try:
            shutil.rmtree(tmp_path.parent, ignore_errors=True)
        except Exception:
            pass

    return PaperToCodeResponse(
        paper_info=paper_info,
        project_info=project,
        warnings=warnings
        + [
            f"report saved at {report_path}",
            "next: call /claude-code/prepare to generate a prompt, or "
            "/claude-code/run with auto_run=true to invoke Claude Code on the project.",
            _dataset_mode_note(paper_info),
        ],
    )


# ---------------------------------------------------------------------------
# Claude Code runner endpoints
# ---------------------------------------------------------------------------


@app.get("/claude-code/status")
def claude_code_status() -> dict:
    """Report whether the local ``claude`` CLI is on PATH."""
    available = is_claude_available()
    if available:
        return {
            "available": True,
            "message": f"claude CLI detected at {claude_executable_path()}",
        }
    return {
        "available": False,
        "message": (
            "claude CLI not found on PATH. You can still call "
            "/claude-code/prepare to generate a prompt and run it manually."
        ),
    }


@app.post("/claude-code/prepare", response_model=ClaudeCodeRunResult)
def claude_code_prepare(project_dir: str) -> ClaudeCodeRunResult:
    """Write the Claude Code prompt to ``prompts/claude_code_reproduce.md`` only."""
    p = Path(project_dir)
    if not p.exists() or not p.is_dir():
        raise HTTPException(status_code=404, detail=f"project_dir not found: {project_dir}")
    try:
        prompt_path = write_claude_code_prompt(str(p))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"failed to write prompt: {exc}") from exc
    return ClaudeCodeRunResult(
        project_dir=str(p),
        prompt_path=prompt_path,
        executed=False,
        success=False,
        command=[],
        message=(
            "Prompt prepared. Open it in your editor and paste it into "
            "Claude Code, or POST to /claude-code/run with auto_run=true."
        ),
    )


@app.post("/claude-code/run", response_model=ClaudeCodeRunResult)
def claude_code_run(req: ClaudeCodeRunRequest) -> ClaudeCodeRunResult:
    """Run Claude Code on a generated project.

    Default behaviour (``auto_run=false``) only writes the prompt. Set
    ``auto_run=true`` to actually invoke the local CLI.
    """
    p = Path(req.project_dir)
    if not p.exists() or not p.is_dir():
        raise HTTPException(status_code=404, detail=f"project_dir not found: {req.project_dir}")
    try:
        result = run_claude_code_on_project(
            str(p),
            auto_run=req.auto_run,
            max_turns=req.max_turns,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"claude-code run failed: {exc}") from exc
    return result


# ---------------------------------------------------------------------------
# arXiv endpoints
# ---------------------------------------------------------------------------


@app.post("/arxiv/download", response_model=ArxivDownloadResult)
def arxiv_download(req: ArxivToCodeRequest) -> ArxivDownloadResult:
    """Download an arXiv PDF (or hit cache) without generating a project."""
    try:
        arxiv_id = normalize_arxiv_id(req.arxiv_input)
    except ArxivInputError as exc:
        raise HTTPException(status_code=400, detail=f"invalid arxiv input: {exc}") from exc

    target = get_cached_pdf_path(arxiv_id)
    was_cached = target.is_file() and not req.force_download

    try:
        path = download_arxiv_pdf(
            arxiv_id,
            force=req.force_download,
        )
    except ArxivInputError as exc:
        raise HTTPException(status_code=400, detail=f"invalid arxiv input: {exc}") from exc
    except ArxivDownloadError as exc:
        raise HTTPException(status_code=502, detail=f"arxiv download failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"arxiv download error: {exc}") from exc

    return ArxivDownloadResult(
        arxiv_id=arxiv_id,
        pdf_path=str(path),
        cached=was_cached,
        message="served from cache" if was_cached else "downloaded",
    )


@app.post("/arxiv-to-code", response_model=None)
def arxiv_to_code(
    req: ArxivToCodeRequest,
    sections: bool = False,
) -> object:
    """Full pipeline starting from an arXiv id / URL.

    With ``sections=true`` the parser uses section-aware extraction and
    the response shape upgrades to
    :class:`ArxivToCodeSectionsResponse` (same fields, plus a
    :class:`DocumentSummary`).
    """
    try:
        arxiv_id = normalize_arxiv_id(req.arxiv_input)
    except ArxivInputError as exc:
        raise HTTPException(status_code=400, detail=f"invalid arxiv input: {exc}") from exc

    try:
        pdf_path = download_arxiv_pdf(arxiv_id, force=req.force_download)
        warnings: list[str] = []
        if sections:
            document, pdf_warnings = _parse_pdf_to_document(str(pdf_path))
            warnings.extend(pdf_warnings)
            ext = get_extractor()
            paper_info: PaperInfo = ext.extract_from_document(document)
            project = generate_pytorch_project(paper_info)
            summary = _build_document_summary(document)
            report_path = write_reproduction_report(
                paper_info,
                project,
                parser_mode="section-aware",
                document_summary=_document_summary_to_dict(summary, document),
            )
        else:
            text, pdf_warnings = _parse_pdf_to_text(str(pdf_path))
            warnings.extend(pdf_warnings)
            ext = get_extractor()
            paper_info = ext.extract(truncate(text, max_chars=12000))
            project = generate_pytorch_project(paper_info)
            report_path = write_reproduction_report(paper_info, project)
    except HTTPException:
        raise
    except ArxivInputError as exc:
        raise HTTPException(status_code=400, detail=f"invalid arxiv input: {exc}") from exc
    except ArxivDownloadError as exc:
        raise HTTPException(status_code=502, detail=f"arxiv download failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"arxiv-to-code failed: {exc}") from exc

    warnings.append(f"report saved at {report_path}")
    warnings.append(
        "next: call /claude-code/prepare to generate a Claude Code prompt, "
        "or /claude-code/run with auto_run=true to invoke it."
    )
    warnings.append(_dataset_mode_note(paper_info))
    if sections:
        return ArxivToCodeSectionsResponse(
            arxiv_id=arxiv_id,
            pdf_path=str(pdf_path),
            paper_info=paper_info,
            project_info=project,
            document_summary=summary,
            warnings=warnings,
        )
    return ArxivToCodeResponse(
        arxiv_id=arxiv_id,
        pdf_path=str(pdf_path),
        paper_info=paper_info,
        project_info=project,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Reproduction evaluation endpoints (Phase 7)
# ---------------------------------------------------------------------------


# In-memory cache of the most recent evaluation result per project.
_LATEST_SCORES: dict[str, ReproductionScore] = {}


@app.post("/evaluate-reproduction", response_model=EvaluateReproductionResult)
def evaluate_reproduction(req: EvaluateReproductionRequest) -> EvaluateReproductionResult:
    """Score a generated project and persist the result.

    Body: see :class:`EvaluateReproductionRequest`. The endpoint:

    * validates the project directory exists,
    * runs the offline evaluator (no network, no real LLM),
    * persists ``reproduction_score.json`` / ``.md`` inside the project,
    * appends a ``## Reproduction Score`` section to the project report,
    * caches the result so ``GET /evaluate-reproduction/latest`` can
      return it without re-running.
    """
    p = Path(req.project_dir)
    if not p.exists() or not p.is_dir():
        raise HTTPException(
            status_code=404, detail=f"project_dir not found: {req.project_dir}"
        )
    try:
        score = evaluate_reproduction_project(
            project_dir=str(p),
            run_tests=req.run_tests,
            run_train=req.run_train,
            run_evaluate=req.run_evaluate,
            timeout_seconds=req.timeout_seconds,
        )
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=500, detail=f"evaluation failed: {exc}"
        ) from exc

    _LATEST_SCORES[str(p.resolve())] = score
    success = score.total_score > 0.0 and score.grade != "F"
    msg_bits = [
        f"total={score.total_score:.2f}",
        f"grade={score.grade}",
    ]
    if score.score_json_path:
        msg_bits.append(f"json={score.score_json_path}")
    if score.score_markdown_path:
        msg_bits.append(f"md={score.score_markdown_path}")
    return EvaluateReproductionResult(
        project_dir=str(p),
        success=success,
        score=score,
        message="; ".join(msg_bits),
    )


@app.get("/evaluate-reproduction/latest", response_model=EvaluateReproductionResult)
def evaluate_reproduction_latest(project_dir: str) -> EvaluateReproductionResult:
    """Return the most recent evaluation for ``project_dir``.

    Re-runs the evaluator if nothing is cached for this path. The
    response shape matches :class:`EvaluateReproductionResult`.
    """
    p = Path(project_dir)
    if not p.exists() or not p.is_dir():
        raise HTTPException(
            status_code=404, detail=f"project_dir not found: {project_dir}"
        )
    key = str(p.resolve())
    cached = _LATEST_SCORES.get(key)
    if cached is not None:
        success = cached.total_score > 0.0 and cached.grade != "F"
        return EvaluateReproductionResult(
            project_dir=key,
            success=success,
            score=cached,
            message=(
                f"cached; total={cached.total_score:.2f}; grade={cached.grade}"
            ),
        )
    # No cache — run a fresh evaluation (default flags) and return it.
    score = evaluate_reproduction_project(project_dir=str(p))
    _LATEST_SCORES[key] = score
    return EvaluateReproductionResult(
        project_dir=key,
        success=score.total_score > 0.0 and score.grade != "F",
        score=score,
        message=(
            f"fresh evaluation; total={score.total_score:.2f}; "
            f"grade={score.grade}"
        ),
    )
