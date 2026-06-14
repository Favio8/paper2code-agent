# Architecture

Paper2Code-Agent is a small, opinionated pipeline. The diagram below
shows the request / data flow from a PDF or arXiv id down to a
reproduction score.

```mermaid
flowchart TD
    A[PDF / arXiv ID] --> B[pdf_parser]
    B --> C[PaperDocument]
    C --> D[paper_extractor]
    D --> E[PaperInfo]
    E --> F[code_generator]
    F --> G[PyTorch project]
    G --> H[dataset adapter]
    G --> I[claude_code_runner]
    I --> J[Tests / Train / Evaluate]
    J --> K[reproduction_evaluator]
    K --> L[ReproductionScore]
    E --> M[report_generator]
    G --> M
    L --> M
    M --> N[reproduction_report.md]
```

## Module map

| Module | Input | Output | Notes |
| --- | --- | --- | --- |
| `app.pdf_parser` | PDF path | `str` (raw text) or `PaperDocument` | PyMuPDF for text, pdfplumber for tables |
| `app.section_parser` | PDF path | `PaperDocument` | Title / abstract / sections / tables / candidate hyperparameters |
| `app.paper_extractor` | text or `PaperDocument` | `PaperInfo` | Default `MockPaperExtractor` (rule-based, offline) |
| `app.dataset_registry` | dataset name list | `DatasetSpec` | Optional HuggingFace adapter hints (no download) |
| `app.code_generator` | `PaperInfo` | `GeneratedProjectInfo` | Writes a runnable PyTorch project under `generated_projects/` |
| `app.report_generator` | `PaperInfo` + project | `reproduction_report.md` | Embeds parser evidence and reproduction score |
| `app.claude_code_runner` | project dir | prompt file (+ optional run) | Default: only writes the prompt; `auto_run=true` invokes local `claude` CLI |
| `app.reproduction_evaluator` | project dir | `ReproductionScore` | Seven weighted dimensions, fully offline |
| `app.arxiv_fetcher` | arXiv id / URL | cached PDF | arxiv.org / export.arxiv.org only |
| `app.main` (FastAPI) | HTTP request | JSON response | 14+ endpoints, see README |
| `frontend/streamlit_app.py` | user input | UI | Imports `app` directly, no HTTP required |

## Data objects

* **`PaperDocument`** — what the section-aware parser returns. It
  carries title / abstract / sections / tables / candidate
  hyperparameters. It is purely additive over the old raw-text
  pipeline: the original `extract(text)` path still works.
* **`PaperInfo`** — the structured information used by the
  code generator. It is intentionally compact: a real LLM extractor
  can fill it, a mock rule-based extractor can fill it, and a human
  can hand-edit the JSON.
* **`GeneratedProjectInfo`** — what the code generator returns.
  Records the project path, files created, smoke test command, and
  report path. Downstream code uses this to drive evaluation and
  reporting.
* **`ReproductionScore`** — the seven-dimension score produced by the
  offline evaluator. Persisted as `reproduction_score.json` and
  `reproduction_score.md`, and appended to `reproduction_report.md`.

## Why the extractor and Claude Code runner are different

* The **Minimax / LLM extractor** is a *static* call: you give it a
  PDF or a `PaperDocument`, it returns a `PaperInfo`. It does not run
  code, write files, or iterate. It is a classification / extraction
  problem, not an agent problem.
* The **Claude Code runner** is an *agent loop*: it reads the
  generated project, edits source files, runs `pytest`, runs
  `python -m src.train`, and writes a run log. It is intentionally
  decoupled from the extractor so the user can choose to invoke it
  (or not), and so it can be re-run after manual edits.

Conflating the two would mean a single network call owns both
"interpret the paper" and "fix the implementation", which is hard to
test, hard to swap, and easy to abuse. Keeping them separate lets us
ship the offline mock extractor today and slot in a real LLM
extractor later without touching the runner.

## Why the default dataset is toy

The generated project always ships with a 10-row in-memory toy
dataset. Reasons:

* The smoke test must run in under a second with no network and no
  extra dependencies.
* The user must be able to inspect the project end-to-end without
  filing a dataset agreement or installing `datasets`.
* Real benchmarks (SST-2, MRPC, AG News, IMDB, TREC, Yelp Polarity,
  DBpedia 14) are recognised by `dataset_registry`, but the default
  config sets `dataset.source: "toy"` and `use_huggingface: false`.
  Switching to a real dataset is a deliberate operator action.

## Why the reproduction score is heuristic, not metric-aligned

The seven dimensions inspect file structure, PaperInfo coverage,
code components, architecture alignment, dataset adapter presence,
smoke test, and train/evaluate readiness. They do **not** compare
model accuracy against the paper's reported numbers. A few reasons:

* We are not training to convergence by default (toy data, few
  epochs).
* The extractor may have made assumptions that move the numbers
  well away from the paper.
* "Faithful reproduction" is a much higher bar than "skeleton
  compiles and trains". The score is meant to flag the obvious gaps
  so an operator can decide what to do next, not to certify
  reproduction.

If a future phase wants metric alignment, the right place to add it
is a new dimension (e.g. `metric_distance`) on top of a real training
run that writes metrics to disk.
