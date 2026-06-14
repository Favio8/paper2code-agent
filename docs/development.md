# Development

Setup, common workflows, and how to extend Paper2Code-Agent.

## Install

```bash
# Clone and enter
cd Paper2Code

# Create a virtual environment
python -m venv .venv
# Windows (Git Bash): source .venv/Scripts/activate
# macOS / Linux:       source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> On Windows, prefer the PyTorch install command from
> <https://pytorch.org/get-started/locally/> if the CPU-only default
> does not match your hardware.

## Run the tests

```bash
pytest -q
```

The full suite is offline:

* No real arXiv / HuggingFace network calls.
* No real LLM calls. The default extractor is `MockPaperExtractor`.
* No real `claude` CLI invocations. Tests only call
  `claude_code_runner` with `auto_run=false`.

Selected sub-suites:

```bash
pytest tests/test_pdf_parser.py -q
pytest tests/test_extractor.py -q
pytest tests/test_code_generator.py -q
pytest tests/test_reproduction_evaluator.py -q
pytest tests/test_api_routes.py -q
```

## Run the backend

```bash
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/docs> for the Swagger UI.

## Run the frontend

```bash
streamlit run frontend/streamlit_app.py
```

The Streamlit app imports `app.*` directly; it does not need the
backend running. If you later add an HTTP path, read the backend
URL from `PAPER2CODE_BACKEND_URL` (default
`http://127.0.0.1:8000`).

## Run the offline demo

```bash
python scripts/run_demo_case.py --force
```

See `docs/demo_case_study.md` for the full output and how to
record a screencast.

## Run with Docker

```bash
docker compose up --build
```

* Backend: <http://127.0.0.1:8000/docs>
* Frontend: <http://127.0.0.1:8501>
* Both services default to `PAPER2CODE_EXTRACTOR=mock` and ship
  without any API keys.

## Project structure

```
.
├── app/                        # backend package
│   ├── main.py                 # FastAPI entry
│   ├── schemas.py              # pydantic models
│   ├── pdf_parser.py           # PDF text + section-aware parsing
│   ├── paper_extractor.py      # text -> PaperInfo
│   ├── dataset_registry.py     # HuggingFace dataset hints
│   ├── code_generator.py       # PaperInfo -> PyTorch project
│   ├── report_generator.py     # reproduction_report.md
│   ├── claude_code_runner.py   # local Claude Code runner
│   ├── reproduction_evaluator.py  # 7-dimension score
│   └── arxiv_fetcher.py        # arXiv PDF download + cache
├── frontend/
│   └── streamlit_app.py
├── examples/
│   └── sample_paper_info.json
├── scripts/
│   └── run_demo_case.py
├── docs/
│   ├── architecture.md
│   ├── demo_case_study.md
│   ├── safety.md
│   └── development.md
├── tests/                      # offline pytest suite
├── generated_projects/         # git-ignored output
├── .github/workflows/ci.yml    # CI
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## How to add a new `DatasetSpec`

Edit `app/dataset_registry.py` and append to `_SPECS`:

```python
DatasetSpec(
    canonical_name="Yelp Review Full",
    aliases=("yelp review full", "yelpfull", "yelp_full"),
    hf_path="yelp_review_full",
    hf_name=None,
    text_field="text",
    label_field="label",
    train_split="train",
    validation_split="test",
    num_labels=5,
    task_type="text classification",
    notes="5-class star rating; long reviews are truncated.",
)
```

Add a test in `tests/test_dataset_registry.py` (mirror
`test_match_dataset_spec_sst2`).

## How to add a new score dimension

The score is a list of named dimensions in
`app/reproduction_evaluator.py`. To add one:

1. Pick a unique name and a weight. The seven existing weights sum
   to 1.0, so the new weight is a rebalance of the existing ones.
2. Add the name → weight to `DIMENSIONS`.
3. Write a private scorer that returns a `ScoreItem` (use
   `_score_*` as a template).
4. Append the call in `evaluate_reproduction_project`.
5. Add tests in `tests/test_reproduction_evaluator.py`.

## How to add a new extractor

1. Subclass `BasePaperExtractor` in `app/paper_extractor.py`.
2. Implement `extract(text) -> PaperInfo` and
   `extract_from_document(doc) -> PaperInfo`.
3. Register it in `get_extractor(name)`.
4. Add a test in `tests/test_extractor.py` that does not call any
   network — fabricate a `PaperDocument` and assert the
   `PaperInfo` fields.

## Test strategy

* All tests are **offline by default**: monkeypatch the arXiv
  fetcher, the LLM extractor, the Claude Code runner, and the
  HuggingFace adapter.
* `tests/test_reproduction_evaluator.py` is the one place we
  actually spawn a subprocess to run the generated project's
  smoke test. It is guarded by `pytest.importorskip("torch")` and
  `pytest.importorskip("pytest")`, and uses a short timeout.
* The CI workflow (`.github/workflows/ci.yml`) runs the same
  `pytest -q` on Python 3.10 and 3.11 with
  `PAPER2CODE_EXTRACTOR=mock` and **no** real API keys.
