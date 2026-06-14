# Paper2Code-Agent v0.1.0

First open-source release of Paper2Code-Agent — an **offline-first**
assistant that turns an AI paper PDF or arXiv ID into a runnable
PyTorch reproduction scaffold, then evaluates the result with a
seven-dimension Reproduction Score.

> Paper2Code-Agent:从 PDF / arXiv 到 PyTorch 复现骨架,再到复现质量
> 评分,全流程本地、可复现、可审计。

## Highlights

* **PDF / arXiv paper input** — upload a PDF or paste an arXiv id /
  URL; the in-disk cache avoids duplicate downloads.
* **Section-aware PDF parsing** — title / abstract / sections /
  tables / candidate hyperparameters, with magic-byte validation
  and a 20 MiB download cap.
* **Structured `PaperInfo` extraction** — default offline
  `MockPaperExtractor`, pluggable surface for future LLM / Claude
  Code / Minimax extractors.
* **PyTorch reproduction scaffold generation** — TextCNN / BiLSTM
  / Transformer / BERT-fallback skeleton written under
  `generated_projects/`.
* **Optional HuggingFace dataset adapters** — seven recognised
  benchmarks (SST-2, MRPC, AG News, IMDB, TREC, Yelp Polarity,
  DBpedia 14) with a 10-row toy in-memory dataset as the default.
* **Claude Code local reproduction runner** — local-only, prompt-
  first, opt-in `auto_run`. Hard rules against `git push`, deleting
  user files, and downloading real datasets.
* **Reproduction Score evaluator** — seven weighted dimensions
  (`project_structure`, `paperinfo_coverage`, `code_component`,
  `architecture_align`, `dataset_adapter`, `runtime_smoke`,
  `readiness`), fully offline, writes
  `reproduction_score.json` / `reproduction_score.md`.
* **Offline demo case study** — `scripts/run_demo_case.py --force`
  produces a runnable TextCNN reproduction and a score card in
  ~15 seconds.
* **Case study bundle runner** — `scripts/run_case_study.py
  --mode offline --force` writes a self-contained artefact tree
  under `docs/case_studies/generated/` that can be cited in a talk
  or resume.
* **Docker Compose support** — `backend` (FastAPI on :8000) and
  `frontend` (Streamlit on :8501) on a single image, defaulting to
  the offline mock extractor.
* **Release audit tool** — `scripts/release_audit.py` performs 14
  static / lightweight checks and writes
  `RELEASE_AUDIT_REPORT.md` + `release_audit.json`.

## What is included

### Backend (`app/`)

| Module | Purpose |
| --- | --- |
| `pdf_parser.py` | PyMuPDF-based text extraction |
| `section_parser.py` | Section-aware `PaperDocument` parsing |
| `paper_extractor.py` | Pluggable `BasePaperExtractor` + `MockPaperExtractor` |
| `code_generator.py` | PyTorch skeleton writer (TextCNN / BiLSTM / Transformer / BERT-fallback) |
| `dataset_registry.py` | Seven-spec HuggingFace adapter (default: toy) |
| `report_generator.py` | Markdown reproduction report writer |
| `reproduction_evaluator.py` | Seven-dimension offline score |
| `claude_code_runner.py` | Local Claude Code runner (prompt-first, opt-in auto-run) |
| `arxiv_fetcher.py` | arXiv downloader with allow-list + magic-byte check |
| `main.py` | FastAPI app, 13+ endpoints, OpenAPI at `/docs` |

### Frontend (`frontend/`)

* `streamlit_app.py` — Streamlit UI that imports `app.*` directly
  and reads `PAPER2CODE_BACKEND_URL` from the environment.

### Scripts (`scripts/`)

* `run_demo_case.py` — offline one-shot demo.
* `run_case_study.py` — offline / opt-in arXiv case study bundle.
* `release_audit.py` — release-readiness audit (this release).

### Documentation (`docs/`)

* `architecture.md` — module map, data flow, design rationale.
* `development.md` — install / test / extend the project.
* `safety.md` — API keys, runner safeguards, arXiv / HuggingFace
  boundaries, public-server warning.
* `demo_talk_track.md` — 3–5 minute demo narration.
* `resume_bullets.md` — Chinese + English resume bullets.
* `case_studies/README.md` + `offline_textcnn_case.md` +
  `real_arxiv_case_template.md`.

## Quick start

### Local (Python)

```bash
# 1) Set up
python -m venv .venv
source .venv/Scripts/activate     # Windows (Git Bash)
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

# 2) Run the offline case study (no network, no LLM, no Claude Code)
python scripts/run_case_study.py --mode offline --force

# 3) Run the backend
uvicorn app.main:app --reload

# 4) Run the frontend (separate terminal)
streamlit run frontend/streamlit_app.py
```

### Docker

```bash
docker compose up --build
```

* Backend: <http://127.0.0.1:8000/docs>
* Frontend: <http://127.0.0.1:8501>
* Both default to `PAPER2CODE_EXTRACTOR=mock` and ship without any
  API keys.

## Safety and limitations

Paper2Code-Agent v0.1.0 is an **offline-first scaffold**, not a
metric-aligned paper reproduction engine. The MVP is explicit about
this in three places: `README.md` → "Scope and Limitations",
`docs/safety.md`, and the Claude Code prompt's hard rules.

* The current MVP focuses on **NLP text classification papers**
  (TextCNN / BiLSTM / Transformer / BERT-fallback). Other domains
  receive a generic PyTorch skeleton and a clear note in the
  report.
* It does **not** claim to fully reproduce arbitrary AI papers.
  The Reproduction Score is a **structural heuristic**, not a
  metric comparison.
* Real HuggingFace datasets are **optional and disabled by
  default** (`dataset.source: "toy"`, `use_huggingface: false`).
  Switching modes is a deliberate operator action.
* Claude Code `auto_run` is **opt-in and local-only**. The default
  is to write `prompts/claude_code_reproduce.md` and stop. When
  invoked, the agent is bound by hard rules that forbid `git push`,
  deleting user files, downloading real datasets, and writing
  secrets.
* arXiv mode (`scripts/run_case_study.py --mode arxiv`) requires
  explicit network permission (`--allow-network`). The downloader
  accepts only `arxiv.org` and `export.arxiv.org`, caps the file
  at 20 MiB, and validates the PDF magic bytes.
* The default extractor is `MockPaperExtractor`. Real LLM
  extractors require the operator to wire in their own API key
  and a class that implements `BasePaperExtractor`.

For a deeper safety discussion see [`docs/safety.md`](safety.md)
and the disclosure policy in [`SECURITY.md`](../SECURITY.md).

## Test status

This v0.1.0 release was verified on Windows 11 / Python 3.11 with
the following **real** results from the same commit:

| Check | Command | Result |
| --- | --- | --- |
| Full test suite | `python -m pytest -q` | **327 passed** (1 warning about a custom mark, harmless) |
| Release audit (skip pytest) | `python scripts/release_audit.py --skip-pytest` | **13 pass / 0 fail / 1 skip** (pytest skipped) |
| Release audit (full) | `python scripts/release_audit.py` | **14 pass / 0 fail / 0 skip** |

`RELEASE_AUDIT_REPORT.md` is committed alongside this release so
reviewers can read the per-check evidence without running the
script.

## Known limitations

* **No OCR for scanned PDFs.** Image-only PDFs yield little text
  from PyMuPDF and a `warnings` entry on the `PaperDocument`. Use
  a text-layer PDF or pre-OCR before upload.
* **Limited to text classification scaffolds in the MVP.** Other
  tasks (regression, generation, ranking) get a generic PyTorch
  skeleton and a note in the report. Domain-specific extractors
  are pluggable but not bundled.
* **Table extraction is heuristic.** Built on simple line / cell
  heuristics, not a full layout parser. Tables in two-column PDFs
  may be merged.
* **Real metric reproduction requires manual verification.** The
  Reproduce Code section in `reproduction_report.md` describes what
  to check; the score is a structural heuristic, not a number that
  matches the original paper.
* **Pair-input datasets such as MRPC are only partially supported.**
  The default `dataset.py` treats samples as single text + label
  pairs. MRPC will run end-to-end on the toy split, but real
  reproduction needs a pair-aware `dataset.py` (left as a manual
  follow-up; see `docs/development.md` for the extension point).

## Acknowledgements

Paper2Code-Agent is built on FastAPI, Pydantic, Streamlit, PyMuPDF,
PyTorch, and the local `claude` CLI. The reproduction-score design
draws on the seven-dimension rubric from the project's
`reproduction_evaluator.py` module.

— Released 2026-06-14. See [`CHANGELOG.md`](../CHANGELOG.md) for
the full per-section history.
