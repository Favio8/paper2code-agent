"""Generate a Markdown reproduction report for a generated project."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .dataset_registry import (
    DatasetSpec,
    get_supported_dataset_specs,
    match_dataset_spec,
)
from .schemas import GeneratedProjectInfo, PaperInfo


def _section(title: str) -> str:
    return f"\n## {title}\n\n"


def _list(items) -> str:
    if not items:
        return "_None_\n"
    return "\n".join(f"- {item}" for item in items) + "\n"


def _kv(label: str, value) -> str:
    if value is None or value == "" or value == []:
        value = "_N/A_"
    return f"- **{label}**: {value}\n"


def _format_parser_evidence(parser_mode: str, document_summary: Optional[dict]) -> str:
    """Render the 'Parser Evidence' section from a DocumentSummary-like dict."""
    if not document_summary:
        return f"\n## Parser Evidence\n\n- **Parser mode**: {parser_mode}\n- (no section-aware evidence collected)\n"

    parts: list[str] = []
    parts.append(f"\n## Parser Evidence\n\n")
    parts.append(f"- **Parser mode**: `{parser_mode}`\n")
    if document_summary.get("title") is not None:
        parts.append(f"- **Detected title**: {document_summary['title']}\n")
    if document_summary.get("abstract_preview"):
        preview = document_summary["abstract_preview"]
        if len(preview) > 500:
            preview = preview[:500] + " …"
        parts.append(f"- **Abstract preview**: {preview}\n")
    section_names = document_summary.get("section_names") or []
    parts.append(f"- **Detected sections** ({len(section_names)}):\n")
    if section_names:
        parts.append(_list(section_names))
    else:
        parts.append("_None_\n")
    parts.append(f"- **Tables extracted**: {document_summary.get('table_count', 0)}\n")
    hps = document_summary.get("hyperparameters") or []
    if hps:
        parts.append(f"- **Candidate hyperparameters** ({len(hps)}):\n")
        for h in hps:
            name = h.get("name", "?")
            value = h.get("value", "?")
            conf = h.get("confidence")
            src = h.get("source") or h.get("page") or "?"
            if conf is not None:
                parts.append(f"  - `{name} = {value}` (conf {conf:.2f}, from {src})\n")
            else:
                parts.append(f"  - `{name} = {value}` (from {src})\n")
    else:
        parts.append("- **Candidate hyperparameters**: _None_\n")
    warnings = document_summary.get("warnings") or []
    if warnings:
        parts.append(f"- **Parser warnings**:\n")
        parts.append(_list(warnings))
    return "".join(parts)


def _format_dataset_adapter(paper: PaperInfo) -> str:
    """Render the 'Dataset Adapter' section.

    The section is purely informational. It surfaces the matched
    :class:`DatasetSpec` (if any), what ``configs/default.yaml`` will
    contain, and how the user can switch from the toy dataset to the
    real benchmark. Never triggers a download.
    """
    detected = list(paper.dataset or [])
    spec: Optional[DatasetSpec] = match_dataset_spec(detected)
    supported = get_supported_dataset_specs()
    supported_names = ", ".join(s.canonical_name for s in supported) or "_None_"

    parts: list[str] = []
    parts.append(_section("Dataset Adapter"))
    parts.append(f"- **Detected dataset names** (from PaperInfo): ")
    parts.append(", ".join(detected) if detected else "_None_")
    parts.append("\n")
    parts.append(f"- **Supported dataset names in this MVP**: {supported_names}\n")

    if spec is None:
        parts.append(
            "- **Matched dataset spec**: _None_. No supported HuggingFace "
            "dataset adapter was matched. The generated project uses a "
            "toy dataset by default.\n"
        )
        parts.append(
            "- **Generated dataset mode**: `toy` (default). To enable a "
            "real dataset you must extend `src/dataset_registry.py` and "
            "add the corresponding :class:`DatasetSpec` to "
            "`app.dataset_registry._SPECS`.\n"
        )
        return "".join(parts)

    parts.append(f"- **Matched dataset spec**: `{spec.canonical_name}`\n")
    parts.append(f"  - HuggingFace path: `{spec.hf_path}`")
    if spec.hf_name:
        parts.append(f", config: `{spec.hf_name}`")
    parts.append("\n")
    parts.append(f"  - text_field: `{spec.text_field}`, label_field: `{spec.label_field}`\n")
    parts.append(
        f"  - splits: train=`{spec.train_split}`, "
        f"validation=`{spec.validation_split}`, test=`{spec.test_split}`\n"
    )
    if spec.num_classes is not None:
        parts.append(f"  - num_classes: {spec.num_classes}\n")
    if spec.notes:
        parts.append(f"  - notes: {spec.notes}\n")

    parts.append(
        "- **Generated dataset mode**: `toy` (default). The matched spec "
        "is written into `src/dataset_registry.py` and the matching "
        "fields into `configs/default.yaml`, but the download does NOT "
        "happen automatically.\n"
    )
    parts.append(
        "- **How to enable real dataset mode**:\n"
        "  1. `pip install datasets`\n"
        "  2. Edit `configs/default.yaml` and set `dataset.source: "
        "\"huggingface\"` (or `dataset.use_huggingface: true`).\n"
        "  3. Re-run `python -m src.train --config configs/default.yaml`.\n"
    )
    return "".join(parts)


def generate_reproduction_report(
    paper: PaperInfo,
    project: GeneratedProjectInfo,
    parser_mode: str = "raw text",
    document_summary: Optional[dict[str, Any]] = None,
) -> str:
    """Build a Markdown reproduction report string.

    Parameters
    ----------
    paper, project:
        Same as before.
    parser_mode:
        "raw text" or "section-aware"; controls the Parser Evidence section.
    document_summary:
        Optional dict-shaped summary (compatible with
        :class:`app.schemas.DocumentSummary`) used to render Parser Evidence.
    """
    parts: list[str] = []
    parts.append(f"# Reproduction Report: {paper.title}\n")
    parts.append("_This report is auto-generated by Paper2Code-Agent. It describes what the system understood from the paper, what skeleton it produced, and what is not faithfully reproduced._\n")

    parts.append(_section("Paper basics"))
    parts.append(_kv("Title", paper.title))
    parts.append(_kv("Task type", paper.task_type))
    parts.append(_kv("Domain", paper.domain))
    parts.append(_kv("Model", paper.model_name))
    parts.append(_kv("Architecture", paper.model_architecture))

    parts.append(_section("Abstract"))
    parts.append((paper.abstract or "_No abstract extracted._").strip() + "\n")

    parts.append(_section("Datasets"))
    parts.append(_list(paper.dataset))

    # Dataset adapter (Phase 6)
    parts.append(_format_dataset_adapter(paper))

    parts.append(_section("Training configuration"))
    parts.append(_kv("Loss function", paper.loss_function))
    parts.append(_kv("Optimizer", paper.optimizer))
    parts.append(_kv("Batch size", paper.batch_size))
    parts.append(_kv("Epochs", paper.epochs))
    parts.append(_kv("Learning rate", paper.learning_rate))

    parts.append(_section("Evaluation metrics"))
    parts.append(_list(paper.metrics))

    parts.append(_section("Key contributions (auto-extracted)"))
    parts.append(_list(paper.key_contributions))

    # Parser evidence (Phase 5)
    parts.append(_format_parser_evidence(parser_mode, document_summary))

    parts.append(_section("Generated project"))
    parts.append(f"- **Project name**: `{project.project_name}`\n")
    parts.append(f"- **Output directory**: `{project.output_dir}`\n")
    parts.append("- **Files created**:\n")
    for f in project.files_created:
        parts.append(f"  - `{f}`\n")
    parts.append(f"- **Smoke test command**: `{project.smoke_test_command}`\n")
    parts.append(f"- **Report path**: `{project.report_path}`\n")

    parts.append(_section("How to run the generated project"))
    parts.append("```bash\n")
    parts.append(f"cd {project.output_dir}\n")
    parts.append("python -m src.train --config configs/default.yaml\n")
    parts.append("python -m src.evaluate --config configs/default.yaml --checkpoint checkpoints/model.pt\n")
    parts.append("pytest tests/test_smoke.py -q\n")
    parts.append("```\n")

    parts.append(_section("Reproduction assumptions"))
    parts.append(_list(paper.reproduction_assumptions))

    parts.append(_section("Unsupported or unclear parts"))
    parts.append(_list(paper.unsupported_or_unclear_parts))

    parts.append(_section("Next steps"))
    parts.append(_list([
        "Replace the toy in-memory dataset with a real benchmark loader.",
        "Tune hyperparameters (batch size, learning rate, epochs) toward paper values.",
        "Plug in a real LLM-based extractor (Claude / OpenAI) to replace the rule-based mock.",
        "Add evaluation scripts for the metrics listed above (accuracy, F1, ...).",
        "Version-pin dependencies and add CI for the smoke tests.",
    ]))

    return "".join(parts)


def write_reproduction_report(
    paper: PaperInfo,
    project: GeneratedProjectInfo,
    path: str | None = None,
    parser_mode: str = "raw text",
    document_summary: Optional[dict[str, Any]] = None,
) -> str:
    """Generate the report and write it to disk. Returns the path."""
    md = generate_reproduction_report(
        paper, project, parser_mode=parser_mode, document_summary=document_summary
    )
    out = Path(path) if path else Path(project.report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    return str(out)
