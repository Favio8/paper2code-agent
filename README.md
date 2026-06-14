<!--
Paper2Code-Agent README
Aesthetic direction: editorial / printed-broadsheet.
Serif (Fraunces) for display, sans (Inter) for body, mono (JetBrains Mono) for code.
Color: paper-cream background, ink-black body, oxblood accent, faded-graphite rules.
Layout: asymmetric — left half is the headline, right half is the metadata column.
Sections are numbered like a magazine: 01 · 02 · 03 …
-->

<div align="center">

# Paper2Code<span style="color:#8B2A1F">·</span>Agent

### *From a PDF to a runnable PyTorch skeleton, without touching your shell history.*

<br>

![status](https://img.shields.io/badge/tests-378%20passing-2E5C2E?style=flat-square&labelColor=0E0E0E)
![audit](https://img.shields.io/badge/release_audit-14%2F14%20pass-2E5C2E?style=flat-square&labelColor=0E0E0E)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11-0E0E0E?style=flat-square)
![license](https://img.shields.io/badge/license-MIT-0E0E0E?style=flat-square)
![extractor](https://img.shields.io/badge/default-Mock%20(rule--based)-8B2A1F?style=flat-square&labelColor=0E0E0E)
![network](https://img.shields.io/badge/offline--first-0E0E0E?style=flat-square)

<br>

**An agentic engineering system for AI / ML paper reproduction.**

Drop in a paper PDF or an arXiv id. Out comes a structured `PaperInfo`,
a runnable PyTorch skeleton, and a heuristic reproduction score — all
without an API key, a real dataset, or an unsupervised Claude Code run.

<sub><i>Vol. 0.1.0 · Spring 2026 · Edition of one.</i></sub>

</div>

---

## Highlights

- **PDF / arXiv input** — upload a PDF or paste an arXiv id / URL.
- **Section-aware parsing** — title / abstract / sections / tables /
  candidate hyperparameters.
- **Structured `PaperInfo` extraction** — default offline Mock
  extractor, pluggable LLM extractor.
- **PyTorch scaffold generation** — TextCNN / BiLSTM / LSTM /
  Transformer / BERT-fallback.
- **Optional HuggingFace adapter** — SST-2, MRPC, AG News, IMDB,
  TREC, Yelp Polarity, DBpedia 14 (toy default).
- **Claude Code reproduction runner** — local-only, opt-in
  `auto_run`.
- **Reproduction Score** — seven weighted dimensions, fully offline.
- **Streamlit + FastAPI** — runs locally, ships with Docker
  Compose.

---

## ✦  THE PREMISE

Most of the work between **reading a paper** and **training a model**
is mechanical: copy the title, the dataset names, the metric list,
hand-write the training loop, glue it to a dataset, hope the smoke
test passes. Paper2Code-Agent compresses that into one command.

It is **not** a paper-reproducing oracle. It is a structured,
auditable, *boring* engineering layer that turns a PDF into a
scaffold you can run, score, and — if you choose — hand to a real
LLM agent for second-pass repairs.

> *Honest scope: NLP text classification. Pluggable LLM extractor
> behind a default Mock. Heuristic Reproduction Score, not a metric
> comparison. Real datasets and Claude Code auto-run are opt-in.*

---

## ✦  AT A GLANCE

<table>
<tr>
<td width="50%" valign="top">

**What it does**
- Parses PDF or arXiv id (section-aware)
- Extracts structured `PaperInfo`
- Generates a PyTorch project skeleton
- Runs the smoke test
- Scores the reproduction across 7 dimensions
- Emits a Markdown report + JSON score

</td>
<td width="50%" valign="top">

**What it does not do**
- ✗ Reproduce arbitrary paper metrics
- ✗ Download real datasets by default
- ✗ Auto-invoke Claude Code
- ✗ Ship with an LLM API key
- ✗ OCR scanned PDFs
- ✗ Lie about what the score means

</td>
</tr>
</table>

---

## ✦ THE PIPELINE

```mermaid
flowchart LR
  A[PDF / arXiv id] --> B[PDF Parser]
  B --> C[PaperDocument]
  C --> D[PaperInfo Extractor]
  D --> E[PyTorch Skeleton]
  E --> F[Dataset Adapter]
  E --> G[Claude Code Runner]
  F --> H[Smoke / Train / Evaluate]
  G --> H
  H --> I[Reproduction Score]
  I --> J[Reproduction Report]
```

See [docs/architecture.md](docs/architecture.md) for the full module
map, data objects, and design rationale.

## Architecture

The high-level **Architecture** is a linear pipeline:

```
PDF / arXiv → PDF Parser → PaperDocument → PaperInfo Extractor
  → PyTorch Skeleton → Dataset Adapter → Smoke / Train / Evaluate
    → Reproduction Score → Markdown Report
```

with two opt-in side-branches: the **Claude Code Runner** (writes a
prompt by default, runs the local CLI when explicitly told to) and
the **LLM Extractor** (the Mock extractor is the default; a stronger
LLM extractor can be swapped in via `PAPER2CODE_EXTRACTOR=claude` and
a real API key). See [docs/architecture.md](docs/architecture.md) for
the full module map.

---

## ✦ 01 · Quick Start

### Local · Python

```bash
python -m venv .venv
source .venv/Scripts/activate          # Windows · Git Bash
# source .venv/bin/activate           # macOS / Linux
pip install -r requirements.txt

uvicorn app.main:app --reload          # backend  → http://127.0.0.1:8000
streamlit run frontend/streamlit_app.py # frontend → http://127.0.0.1:8501
```

### Docker

```bash
docker compose up --build
# backend  → http://127.0.0.1:8000/docs
# frontend → http://127.0.0.1:8501
```

Both default to `PAPER2CODE_EXTRACTOR=mock` and ship **without** any
API keys.

### Offline demo · one command

```bash
python scripts/run_demo_case.py --force
```

Generates `generated_projects/demo_textcnn_reproduction/`, runs the
smoke test, and writes `reproduction_score.{json,md}`. Zero network,
zero LLM, zero Claude Code. See
[docs/demo_case_study.md](docs/demo_case_study.md) for what to point
a screencast at.

### Reproducible case study

```bash
# default offline
python scripts/run_case_study.py --mode offline --force

# opt-in: real arXiv
python scripts/run_case_study.py --mode arxiv \
    --arxiv-id 1408.5882 --allow-network --force
```

---

## Demo Workflow

The canonical **Demo Workflow** has seven steps, all runnable from
the local shell or the Streamlit UI:

1. **Start the backend** — `uvicorn app.main:app --reload`
2. **Start the frontend** — `streamlit run frontend/streamlit_app.py`
3. **Enter arXiv ID or upload PDF** — Streamlit or
   `POST /arxiv-to-code`
4. **Generate project** — Streamlit "2. Generate" or
   `POST /paper-to-code`
5. **Prepare Claude Code prompt** — `POST /claude-code/prepare`
6. **Evaluate reproduction** — `POST /evaluate-reproduction`
7. **View score** — `reproduction_score.md` or the report's
   `## Reproduction Score` section

The whole pipeline can also be exercised end-to-end with one
offline command:

```bash
python scripts/run_demo_case.py --force
```

See [docs/demo_case_study.md](docs/demo_case_study.md) for what
that script writes and how to record a screencast.

---

## ✦ 02 · Case Studies · The Two Real arXiv Runs Shipped with v0.1.0

The full per-step bundles under `docs/case_studies/generated/` are
**git-ignored** on purpose (large generated code; reproducible from
any arXiv id). The durable, cite-able summary is
[real_world_sanity_checks.md](docs/case_studies/real_world_sanity_checks.md).

| arXiv | Title | Detected | Task | Score | Grade | Scope |
|---|---|---|---|---|---|---|
| [`1408.5882`](https://arxiv.org/abs/1408.5882) | Convolutional Neural Networks for Sentence Classification | `TextCNN` | text classification | **0.86** | **A** | in-scope |
| [`1706.03762`](https://arxiv.org/abs/1706.03762) | Attention Is All You Need | `Transformer` | machine translation | **0.82** | B | out-of-scope, with warning |

The Vaswani 2017 run is the canonical **stress test**: machine
translation is *recognised* by the extractor, *scored honestly*,
and the report carries an explicit `> ⚠️ Out-of-scope warning`.

---

## ✦ 03 · API SURFACE

## API Reference

| Method | Path | Purpose |
|---|---|---|
| `GET`  | `/` | project blurb |
| `GET`  | `/health` | health check |
| `POST` | `/parse-paper` | PDF → `PaperInfo` (multipart, `?sections=true` for section-aware) |
| `POST` | `/parse-paper-document` | PDF → full `PaperDocument` |
| `POST` | `/generate-project` | `PaperInfo` → PyTorch skeleton |
| `POST` | `/paper-to-code` | one-shot: PDF → skeleton in one call |
| `GET`  | `/claude-code/status` | is the local `claude` CLI available? |
| `POST` | `/claude-code/prepare` | writes `prompts/claude_code_reproduce.md` only |
| `POST` | `/claude-code/run` | opt-in: actually runs the local CLI |
| `POST` | `/arxiv/download` | download arXiv PDF, no project generation |
| `POST` | `/arxiv-to-code` | arXiv id → skeleton in one call |
| `POST` | `/evaluate-reproduction` | score a generated project |
| `GET`  | `/evaluate-reproduction/latest` | last score (in-memory cache) |

One-liner:

```bash
curl -F "file=@examples/sample.pdf" http://127.0.0.1:8000/paper-to-code
```

---

## ✦ 04 · Scope and Limitations

> *Read this paragraph before you cite the score in a paper.*

- **Task scope.** The MVP targets **NLP text classification**
  (`TextCNN`, `BiLSTM`, `LSTM`, `Transformer` encoder, `BERT`
  fallback). Other tasks — machine translation, QA, summarisation,
  ranking — are *recognised* so `paper_info.task_type` is honest,
  and the reproduction report carries an explicit
  `> ⚠️ Out-of-scope warning`. The generated skeleton is a
  simplified architecture demo, not a faithful reproduction of the
  paper's metrics.
- **Score is heuristic.** The 7-dimension Reproduction Score
  measures *structural completeness and runnability*. It is **not**
  the paper's reported metric. A high score does not mean the paper
  has been reproduced. A moderate score on a famous out-of-scope
  paper is the honest answer.
- **No real datasets by default.** Generated projects default to
  `dataset.source: "toy"` and `use_huggingface: false`. HuggingFace
  benchmarks (SST-2, MRPC, AG News, IMDB, TREC, Yelp Polarity,
  DBpedia 14) are available behind the dataset adapter — you flip
  those flags by hand and run `python src/train.py` yourself.
- **Claude Code is opt-in.** `/claude-code/prepare` only writes a
  prompt. `/claude-code/run` with `auto_run=true` is the
  *explicit* path that actually spawns the local `claude` CLI. The
  prompt embeds hard rules against `git push`, file deletion,
  long-running services, real dataset downloads, and
  secret-writing.
- **No OCR.** Image-only / scanned PDFs fall back to whatever text
  PyMuPDF can extract (often empty) and the report records a
  warning.

For the full guardrail list see [docs/safety.md](docs/safety.md).

---

## ✦ 05 · PROJECT LAYOUT

```
paper2code-agent/
├── app/                 # core modules
│   ├── main.py
│   ├── schemas.py
│   ├── pdf_parser.py
│   ├── section_parser.py
│   ├── paper_extractor.py
│   ├── code_generator.py
│   ├── dataset_registry.py
│   ├── claude_code_runner.py
│   ├── reproduction_evaluator.py
│   ├── report_generator.py
│   ├── arxiv_fetcher.py
│   └── utils.py
├── frontend/streamlit_app.py
├── scripts/
│   ├── run_demo_case.py
│   ├── run_case_study.py
│   └── release_audit.py
├── tests/               # 378 tests
├── docs/
│   ├── architecture.md
│   ├── safety.md
│   ├── case_studies/
│   │   ├── real_world_sanity_checks.md   ← shipped with v0.1.0
│   │   ├── real_arxiv_case_template.md
│   │   └── offline_textcnn_case.md
│   └── release_notes_v0.1.0.md
├── examples/
├── generated_projects/  # git-ignored
├── docs/case_studies/generated/   # git-ignored bundles
├── Dockerfile
├── docker-compose.yml
├── PROJECT_OVERVIEW.md
├── RELEASE_AUDIT_REPORT.md
└── VERSION
```

A generated skeleton looks like:

```
generated_projects/textcnn_reproduction/
├── README.md
├── configs/default.yaml
├── src/
│   ├── model.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── tests/test_smoke.py
├── paper_info.json
├── reproduction_plan.md
├── reproduction_report.md
├── reproduction_score.json
├── reproduction_score.md
├── prompts/claude_code_reproduce.md
└── checkpoints/model.pt
```

---

## ✦ 06 · Release Audit

## Release Audit

Before tagging a release, run the bundled audit. 14 static /
lightweight checks (required files, README quality, doc link
check, secret scan, `.gitignore`, Python import check, API route
check, scripts `--help`, offline demo smoke, Docker static, CI
config, pytest, exaggeration-claim check, large-file check).

```bash
python scripts/release_audit.py --skip-pytest   # fast pre-push
python scripts/release_audit.py                  # full (runs pytest)
```

| | pass | fail | skip | total |
|---|---|---|---|---|
| `--skip-pytest` | 13 | 0 | 1 | 14 |
| `full`          | 14 | 0 | 0 | 14 |

A `fail` is a release blocker. A `skip` means the check could not
run; the operator should read the rationale. The full report is in
[RELEASE_AUDIT_REPORT.md](RELEASE_AUDIT_REPORT.md) (regenerate
anytime).

---

## ✦ 07 · GUIDES & READING ORDER

If this is your first time with the project, read in this order:

1. **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)** — the one-pager.
2. **[docs/architecture.md](docs/architecture.md)** — module map
   and data objects.
3. **[docs/case_studies/real_world_sanity_checks.md](docs/case_studies/real_world_sanity_checks.md)**
   — the two real arXiv runs, the honest scores, the out-of-scope
   warning.
4. **[docs/safety.md](docs/safety.md)** — the full guardrail list.
5. **[docs/case_studies/real_arxiv_case_template.md](docs/case_studies/real_arxiv_case_template.md)**
   — operator notes for the arXiv mode.
6. **[docs/demo_case_study.md](docs/demo_case_study.md)** — what
   the offline demo writes and how to record a screencast.
7. **[docs/development.md](docs/development.md)** — install, test,
   and how to extend (new `DatasetSpec`, new score dimension, new
   extractor).
8. **[docs/release_notes_v0.1.0.md](docs/release_notes_v0.1.0.md)**
   — what shipped in this edition.

> **Case Studies · Index** —
> [docs/case_studies/README.md](docs/case_studies/README.md) is the
> canonical index of every case study, talk track, and resume bullet:
> [docs/demo_talk_track.md](docs/demo_talk_track.md) · 3–5 minute demo
> narration · [docs/resume_bullets.md](docs/resume_bullets.md) · Chinese
> + English resume bullets, plus an anti-claims checklist.

---

## ✦ 08 · PHASE LEDGER

| Phase | Shipped |
|---|---|
| 1 – 4 | PDF parsing, PaperInfo extraction, code generation, report generation |
| 5 | Section-aware PDF parsing + `PaperDocument` |
| 6 | Optional HuggingFace dataset adapter |
| 7 | Reproduction Score evaluator |
| 8 | Productization · demo case study · Docker · CI |
| 9 | Case studies · talk track · resume material |
| 10 | Block-aware title extraction + machine-translation warning |
| 11 | Title priority fix · model-detection priority fix · real arXiv sanity sweep |

---

<div align="center">

<sub>

*This document is hand-edited. Numbers in the badges, the score
table, and the audit table are the values observed on the
v0.1.0 branch at release time. Re-run `pytest -q` and
`release_audit.py` to refresh.*

</sub>

<br>

**Paper2Code·Agent** — *Spring 2026, edition of one.*

</div>
