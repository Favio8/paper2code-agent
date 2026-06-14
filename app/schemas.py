"""Structured data definitions for the Paper2Code pipeline."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class PaperInfo(BaseModel):
    """Structured information extracted from a research paper."""

    title: str = Field(..., description="Paper title")
    abstract: str = Field(default="", description="Paper abstract")
    task_type: str = Field(..., description="High-level task, e.g. 'text classification'")
    domain: str = Field(default="nlp", description="Research domain, e.g. 'nlp', 'cv'")
    model_name: str = Field(..., description="Short name of the proposed model")
    model_architecture: str = Field(
        default="", description="High-level description of model architecture"
    )
    dataset: List[str] = Field(default_factory=list, description="Datasets used in the paper")
    loss_function: str = Field(default="cross_entropy", description="Loss function name")
    metrics: List[str] = Field(
        default_factory=lambda: ["accuracy"], description="Evaluation metrics"
    )
    optimizer: str = Field(default="adam", description="Optimizer name")
    batch_size: Optional[int] = Field(default=32, description="Training batch size")
    epochs: Optional[int] = Field(default=3, description="Number of training epochs")
    learning_rate: Optional[float] = Field(default=1e-3, description="Learning rate")
    key_contributions: List[str] = Field(
        default_factory=list, description="Key contributions claimed by the paper"
    )
    reproduction_assumptions: List[str] = Field(
        default_factory=list,
        description="Assumptions we made to make reproduction feasible",
    )
    unsupported_or_unclear_parts: List[str] = Field(
        default_factory=list, description="Parts of the paper that the MVP cannot reproduce"
    )


class GeneratedProjectInfo(BaseModel):
    """Information about a generated PyTorch reproduction project."""

    project_name: str
    output_dir: str
    files_created: List[str]
    smoke_test_command: str
    report_path: str


class ParsePaperResponse(BaseModel):
    paper_info: PaperInfo
    text_length: int
    warnings: List[str] = Field(default_factory=list)


class PaperToCodeResponse(BaseModel):
    paper_info: PaperInfo
    project_info: GeneratedProjectInfo
    warnings: List[str] = Field(default_factory=list)


class ClaudeCodeRunRequest(BaseModel):
    """Request to run Claude Code on a generated project."""

    project_dir: str = Field(..., description="Absolute or repo-relative path to the generated project")
    auto_run: bool = Field(default=False, description="If true, invoke the local claude CLI; otherwise just write the prompt")
    max_turns: Optional[int] = Field(
        default=None,
        description="Optional cap on agent turns. Forwarded as --max-turns when supported by the CLI.",
    )


class ClaudeCodeRunResult(BaseModel):
    """Result of preparing or running Claude Code on a project."""

    project_dir: str
    prompt_path: str
    log_path: Optional[str] = None
    executed: bool = False
    success: bool = False
    command: List[str] = Field(default_factory=list)
    message: str = ""


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------


class ArxivToCodeRequest(BaseModel):
    """Request to run the full paper-to-code flow on an arXiv ID / URL."""

    arxiv_input: str = Field(
        ...,
        description="arXiv ID ('2310.06825', 'arXiv:2310.06825') or URL ('https://arxiv.org/abs/...')",
    )
    force_download: bool = Field(
        default=False,
        description="Re-download the PDF even if a cached copy exists.",
    )


class ArxivDownloadResult(BaseModel):
    """Result of just downloading an arXiv PDF (no project generation)."""

    arxiv_id: str
    pdf_path: str
    cached: bool
    message: str = ""


class ArxivToCodeResponse(BaseModel):
    """Result of the arXiv-to-code end-to-end flow."""

    arxiv_id: str
    pdf_path: str
    paper_info: PaperInfo
    project_info: GeneratedProjectInfo
    warnings: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Section-aware parsing
# ---------------------------------------------------------------------------


class PaperSection(BaseModel):
    """A recognised section inside a paper (e.g. 'Introduction')."""

    name: str
    text: str
    start_page: Optional[int] = None
    end_page: Optional[int] = None


class PaperTable(BaseModel):
    """A table extracted from a PDF page."""

    page: int
    caption: Optional[str] = None
    markdown: str
    raw: Optional[List[List[str]]] = None


class HyperparameterCandidate(BaseModel):
    """A possible hyperparameter value found in the paper."""

    name: str
    value: str
    source: str
    page: Optional[int] = None
    confidence: float = 0.5


class PaperDocument(BaseModel):
    """Structured representation of a parsed PDF.

    Returned by the section-aware parser. Existing
    :class:`PaperInfo` flows are unchanged; this is purely additive
    and gives downstream extractors a richer view of the paper.
    """

    title: Optional[str] = None
    abstract: Optional[str] = None
    raw_text: str
    sections: List[PaperSection] = Field(default_factory=list)
    tables: List[PaperTable] = Field(default_factory=list)
    candidate_hyperparameters: List[HyperparameterCandidate] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class ParsePaperDocumentResponse(BaseModel):
    paper_document: PaperDocument


class ParsePaperSectionsResponse(BaseModel):
    paper_info: PaperInfo
    text_length: int
    document_summary: Optional["DocumentSummary"] = None
    warnings: List[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    """Lightweight summary of a PaperDocument for API responses."""

    title: Optional[str] = None
    abstract_preview: Optional[str] = None
    section_names: List[str] = Field(default_factory=list)
    table_count: int = 0
    hyperparameter_count: int = 0
    parser_mode: str = "section-aware"
    warnings: List[str] = Field(default_factory=list)


class PaperToCodeSectionsResponse(BaseModel):
    paper_info: PaperInfo
    project_info: GeneratedProjectInfo
    document_summary: Optional[DocumentSummary] = None
    warnings: List[str] = Field(default_factory=list)


class ArxivToCodeSectionsResponse(BaseModel):
    arxiv_id: str
    pdf_path: str
    paper_info: PaperInfo
    project_info: GeneratedProjectInfo
    document_summary: Optional[DocumentSummary] = None
    warnings: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Reproduction evaluation (Phase 7)
# ---------------------------------------------------------------------------


class ScoreItem(BaseModel):
    """A single dimension in the Reproduction Score."""

    name: str = Field(..., description="Short dimension name, e.g. 'project_structure'")
    score: float = Field(..., ge=0.0, description="Achieved score for this dimension")
    max_score: float = Field(default=1.0, ge=0.0, description="Maximum possible score")
    passed: bool = Field(..., description="True if score >= 0.5 (or its own threshold)")
    evidence: List[str] = Field(
        default_factory=list, description="Short bullets explaining the score"
    )
    warnings: List[str] = Field(
        default_factory=list, description="Caveats that did not penalise the score"
    )
    weight: float = Field(default=0.0, description="Weight used in the total_score sum")


class ReproductionScore(BaseModel):
    """The full reproduction quality score for a generated project."""

    project_dir: str
    total_score: float = Field(..., ge=0.0, le=1.0)
    max_score: float = Field(default=1.0)
    grade: str = Field(..., description="Letter grade: A / B / C / D / F")
    items: List[ScoreItem] = Field(default_factory=list)
    generated_at: str = Field(..., description="ISO-8601 UTC timestamp")
    summary: str = ""
    recommendations: List[str] = Field(default_factory=list)
    score_json_path: Optional[str] = None
    score_markdown_path: Optional[str] = None


class EvaluateReproductionRequest(BaseModel):
    """Request body for ``POST /evaluate-reproduction``."""

    project_dir: str = Field(..., description="Path to a generated Paper2Code project")
    run_tests: bool = Field(default=True, description="Run the generated project's smoke test")
    run_train: bool = Field(default=True, description="Run ``python -m src.train``")
    run_evaluate: bool = Field(default=True, description="Run ``python -m src.evaluate``")
    timeout_seconds: int = Field(
        default=120, ge=1, le=600, description="Per-command timeout in seconds"
    )


class EvaluateReproductionResult(BaseModel):
    """Response body for ``POST /evaluate-reproduction``."""

    project_dir: str
    success: bool
    score: ReproductionScore
    message: str = ""
