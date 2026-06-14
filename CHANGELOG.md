# Changelog

All notable changes to Paper2Code-Agent are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-06-14

### Added

* PDF upload parsing (PyMuPDF) with text extraction.
* Section-aware PDF parsing that returns a structured
  `PaperDocument { title, abstract, sections, tables,
  candidate_hyperparameters, warnings }`.
* Pluggable paper extractor with a default offline
  `MockPaperExtractor`. Pluggable surface for future
  Claude-like / Minimax extractors.
* PyTorch project skeleton generator (TextCNN / BiLSTM /
  Transformer / BERT-fallback) that writes a runnable project
  under `generated_projects/`.
* Optional HuggingFace dataset adapter with seven supported
  benchmarks (SST-2, MRPC, AG News, IMDB, TREC, Yelp Polarity,
  DBpedia 14). Default mode is `toy`; switching to real data
  is a deliberate operator action.
* Local-only Claude Code reproduction runner with prompt-first,
  opt-in execution (`auto_run=false` by default). Prompt has
  hard rules against `git push`, deletion of user files, and
  long-running services.
* arXiv URL / ID input with normalised id handling, in-disk
  PDF cache, magic-byte validation, 20 MiB download cap, and
  domain allow-list (`arxiv.org`, `export.arxiv.org`).
* Seven-dimension offline Reproduction Score evaluator
  (`project_structure`, `paperinfo_coverage`, `code_component`,
  `architecture_align`, `dataset_adapter`, `runtime_smoke`,
  `readiness`) that writes `reproduction_score.json` /
  `reproduction_score.md` and appends a `## Reproduction
  Score` section to `reproduction_report.md`.
* FastAPI backend with 14+ endpoints (parsing, generation,
  arXiv, Claude Code runner, evaluation, health).
* Streamlit frontend that imports `app.*` directly and reads
  `PAPER2CODE_BACKEND_URL` from the environment.
* Offline demo case study runner (`scripts/run_demo_case.py`).
* Case study runner with offline + arxiv modes
  (`scripts/run_case_study.py`). arxiv mode is opt-in
  (`--allow-network`).
* Release audit script (`scripts/release_audit.py`) that
  performs 14 static and lightweight checks and produces
  `release_audit.json` and `RELEASE_AUDIT_REPORT.md`.
* Docker / docker-compose setup that defaults to the offline
  mock extractor.
* GitHub Actions CI on Python 3.10 and 3.11 with
  `PAPER2CODE_EXTRACTOR=mock`.
* Documentation: `README.md`, `docs/architecture.md`,
  `docs/development.md`, `docs/safety.md`,
  `docs/demo_talk_track.md`, `docs/resume_bullets.md`,
  `docs/case_studies/README.md`,
  `docs/case_studies/offline_textcnn_case.md`,
  `docs/case_studies/real_arxiv_case_template.md`.
* 280+ offline pytest tests covering parsing, extraction,
  code generation, report generation, the Claude Code
  runner, the arXiv fetcher, the HuggingFace adapter, the
  reproduction evaluator, the API surface, the demo / case
  study scripts, and the productization artefacts.

### Changed

* Code generator: README template no longer relies on
  `str.format` (avoids `KeyError` on braces in Bash code
  blocks).
* Reproduction evaluator: weights are now explicit per
  dimension and sum to 1.0.
* README rewritten with Highlights, Mermaid architecture,
  Demo Workflow, Quick Start, Case Studies, and explicit
  Scope and Limitations.

### Fixed

* Title heuristic in section parser no longer picks the
  first body line when the body starts with "Abstract".
* Hyper-parameter regex rules handle natural English
  phrasings (e.g. "Adam optimizer, learning rate 1e-3").
* `MockPaperExtractor.build_prompt_from_document` is
  exposed as a module-level function, not a method.
* HuggingFace adapter validates `text_field` and
  `label_field` against the dataset columns before indexing,
  returning a clear `KeyError`.

### Security

* `.gitignore` excludes `generated_projects/`, `.cache/`,
  `uploads/`, `docs/case_studies/generated/`, `release_audit.json`,
  `.env`, and `.env.*`.
* The Claude Code runner strips `ANTHROPIC_API_KEY`,
  `OPENAI_API_KEY`, `MINIMAX_API_KEY`, and
  `MINIMAX_AUTH_TOKEN` from the spawned process environment
  as a defense in depth.
* Secret redaction (`sk-...`, `sk-ant-...`,
  `ANTHROPIC_API_KEY=...`, `Bearer ...`) is applied to
  Claude Code runner logs, case study run logs, and the
  release audit report.
* The release audit's secret scan walks the repository
  with a deny-list of well-known key shapes.

## Known limitations

* **Scope** — the MVP focuses on **NLP text classification**
  papers (TextCNN / BiLSTM / Transformer / BERT-fallback).
  Other domains get a generic PyTorch skeleton and a clear
  note in the report.
* **Extractor** — the default `MockPaperExtractor` is
  rule-based and deterministic. Real LLM extractors require
  the user to wire in their own API key and a class that
  implements `BasePaperExtractor`.
* **Reproduction Score** — the seven-dimension score is a
  structural heuristic, not a metric-aligned benchmark.
  Full paper metric reproduction is **not** guaranteed.
* **Datasets** — the generated project ships with a 10-row
  toy in-memory dataset. Real HuggingFace datasets are
  opt-in (`dataset.source: "huggingface"` plus
  `pip install datasets`).
* **Claude Code runner** — local-only; the agent is
  instructed to stay inside the project directory. Do not
  expose `POST /claude-code/run?auto_run=true` on a public
  network.
* **OCR** — none. Image-only PDFs yield little text from
  PyMuPDF and a warning in the `PaperDocument`.

[Unreleased]: https://github.com/Alex-Walker/Paper2Code-Agent/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Alex-Walker/Paper2Code-Agent/releases/tag/v0.1.0
