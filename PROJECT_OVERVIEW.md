# Project Overview

> **Paper2Code-Agent** is an agentic engineering system for AI / ML
> paper reproduction. Given a paper PDF or an arXiv id, it parses the
> paper, extracts structured information, generates a runnable PyTorch
> reproduction scaffold, and scores the reproduction quality. The
> default path is **fully offline**: no API key, no real dataset, no
> automatic Claude Code run. Real training, real HuggingFace datasets,
> and Claude Code auto-run are all **explicit opt-in**.

## Scope and what it is not

* The **MVP scope is NLP text classification**. The detected model
  families that have real skeletons are `TextCNN`, `BiLSTM`, `LSTM`,
  `Transformer` (encoder), and `BERT` (encoder fallback). Out-of-scope
  tasks (machine translation, QA, summarisation, ranking, …) are
  *recognised* by the extractor so `paper_info.task_type` is honest,
  and the reproduction report carries an explicit
  `> ⚠️ Out-of-scope warning` — but the generated scaffold is a
  simplified architecture demo, **not** a faithful reproduction of the
  paper's metrics.
* The **Reproduction Score is a heuristic structural checklist**
  (project structure, paper_info coverage, code completeness,
  architecture alignment, dataset adapter, smoke test, readiness). It
  is **not** the original paper's reported metric. A high score does
  not mean the paper has been reproduced. A moderate score on a
  famous out-of-scope paper is the honest answer.
* The default extractor is `MockPaperExtractor` (rule-based, offline,
  deterministic). It is pluggable: a stronger LLM extractor can be
  swapped in via `PAPER2CODE_EXTRACTOR=claude` and a real API key. The
  Claude / LLM extractor in the repo is shipped as a skeleton, not a
  hidden default.
* The default `dataset.source` in every generated project is
  `toy` and `use_huggingface: false`. Real HuggingFace datasets
  (SST-2, MRPC, AG News, IMDB, TREC, Yelp Polarity, DBpedia 14) are
  available behind the dataset adapter, but you have to flip those
  flags by hand and run `python src/train.py` yourself.
* The default case study (`scripts/run_case_study.py --mode offline`)
  does not access the network. The arXiv mode requires
  `--allow-network` and refuses to run without it; the downloaded PDF
  is cached under `.cache/arxiv/` and is git-ignored.

## End-to-end pipeline

```
PDF / arXiv ID
  → PDF Parser (PyMuPDF, block-aware title extraction)
    → Section-aware PaperDocument
      → PaperInfo Extractor (Mock by default, pluggable LLM extractor)
        → PyTorch Project Generator
          → Dataset Adapter (toy default, optional HuggingFace)
            → Claude Code Runner (opt-in, default: prepare only)
              → Tests / Train / Evaluate
                → Reproduction Score (heuristic, 7 weighted dimensions)
                  → Reproduction Report (Markdown)
```

## Core modules

| Module | Role |
| --- | --- |
| `app/pdf_parser.py` + `app/section_parser.py` | Parse PDF; block-aware title extraction (handles PyMuPDF-split license blocks, NeurIPS / ICML footers, two-line titles). |
| `app/arxiv_fetcher.py` | Download arXiv PDF with domain allow-list, magic-byte check, 20 MiB cap, atomic cache writes. |
| `app/paper_extractor.py` | Extract `PaperInfo`. Model detection priority: title patterns → title + abstract + Method / Architecture sections → full-text fallback. Related Work / References are deliberately down-weighted. |
| `app/code_generator.py` + `app/dataset_registry.py` | Generate the PyTorch project skeleton; supports the four MVP model families and 7 HuggingFace benchmarks. |
| `app/claude_code_runner.py` | Local Claude Code CLI runner. `auto_run=false` is the default and is safe to call from automation; `auto_run=true` is opt-in. The prompt embeds hard rules against `git push`, file deletion, long-running services, real datasets, and secret-writing. |
| `app/reproduction_evaluator.py` | 7-dimension weighted heuristic Reproduction Score; explicit out-of-scope warning for non-MVP tasks. |
| `app/report_generator.py` | Markdown report with a `Parser Evidence` section. |
| `app/main.py` | FastAPI backend (`/paper-to-code`, `/arxiv-to-code`, `/claude-code/prepare`, `/claude-code/run`, `/evaluate-reproduction`, …). |
| `frontend/streamlit_app.py` | Streamlit UI. |
| `Dockerfile` + `docker-compose.yml` | One-shot local stack. |
| `.github/workflows/ci.yml` | GitHub Actions CI using the mock extractor. |

## Real arXiv cases shipped with v0.1.0

The summary lives at
[`docs/case_studies/real_world_sanity_checks.md`](docs/case_studies/real_world_sanity_checks.md).
The full per-step bundles under `docs/case_studies/generated/`
are git-ignored on purpose; regenerate them with
`scripts/run_case_study.py --mode arxiv --arxiv-id <id> --allow-network --force`.

| arXiv | Title | Detected model | Detected task | Score | Grade | Scope |
| --- | --- | --- | --- | --- | --- | --- |
| `1408.5882` | Convolutional Neural Networks for Sentence Classification | `TextCNN` | `text classification` | 0.86 | A | in-scope |
| `1706.03762` | Attention Is All You Need | `Transformer` | `machine translation` | 0.82 | B | out-of-scope (with warning) |

## Current state (as of this revision)

These numbers are a snapshot. The auditor and the test suite both
fail loudly if a regression slips in, so before tagging a release
re-run them and update the numbers here.

* **`python -m pytest -q`** → 378 passed (last run on this branch).
* **`python scripts/release_audit.py --skip-pytest`** → 14 checks, 13 pass / 0 fail / 1 skip.
* **`python scripts/release_audit.py`** (full, includes pytest) → 14 checks, 14 pass / 0 fail / 0 skip.

See [`RELEASE_AUDIT_REPORT.md`](RELEASE_AUDIT_REPORT.md) (generated by
`scripts/release_audit.py` — re-run anytime) and
[`docs/release_notes_v0.1.0.md`](docs/release_notes_v0.1.0.md) for the
release notes.

## Repository layout (top level)

```
paper2code-agent/
├── app/                 # core modules
├── frontend/            # Streamlit UI
├── scripts/             # run_case_study.py / run_demo_case.py / release_audit.py
├── tests/               # 366 tests
├── docs/                # architecture, safety, case_studies, release notes
├── generated_projects/  # git-ignored generated scaffolds
├── docs/case_studies/generated/   # git-ignored per-step bundles
├── .cache/              # git-ignored arXiv / demo cache
├── Dockerfile + docker-compose.yml
├── README.md
├── PROJECT_OVERVIEW.md
├── RELEASE_AUDIT_REPORT.md
└── VERSION
```

## Safety in one paragraph

API keys are never committed (`.env` is git-ignored and the
Claude Code runner strips them defensively). The arXiv fetcher
allows only `arxiv.org` / `export.arxiv.org` and validates the PDF
magic bytes. The generated projects default to a toy in-memory
dataset with `use_huggingface: false`. The Claude Code runner
prompt forbids `git push`, file deletion, long-running services,
real dataset downloads, and secret-writing. The
`scripts/release_audit.py` script is a defense-in-depth gate that
runs before any release tag is created. Read
[`docs/safety.md`](docs/safety.md) for the full list.

## How to start

* **Offline default demo (no network, no LLM)**
  ```bash
  python scripts/run_case_study.py --mode offline --force
  ```
* **End-to-end with a real arXiv id (opt-in network)**
  ```bash
  python scripts/run_case_study.py --mode arxiv \
      --arxiv-id 1408.5882 --allow-network --force
  ```
* **Streamlit UI + FastAPI backend**
  ```bash
  uvicorn app.main:app --reload
  streamlit run frontend/streamlit_app.py
  ```
* **Audit before tagging a release**
  ```bash
  python scripts/release_audit.py
  ```
