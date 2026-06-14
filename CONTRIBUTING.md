# Contributing to Paper2Code-Agent

Thanks for considering a contribution. Paper2Code-Agent is an
**offline-first** open-source project: every contribution must
keep the default test pipeline free of real network calls, real
LLM calls, real Claude Code invocations, and real HuggingFace
downloads.

## Install

```bash
# 1) Clone and enter
git clone https://github.com/Alex-Walker/Paper2Code-Agent.git
cd Paper2Code-Agent

# 2) Virtualenv
python -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# macOS / Linux:
source .venv/bin/activate

# 3) Dependencies
pip install -r requirements.txt
```

> On Windows, prefer the PyTorch install command from
> <https://pytorch.org/get-started/locally/> if the CPU-only
> default does not match your hardware.

## Run the tests

```bash
pytest -q
```

The full suite is **offline**:

* No real arXiv / HuggingFace / LLM / Claude Code calls.
* The default extractor is `MockPaperExtractor`.
* The Claude Code runner is only invoked with
  `auto_run=false`.

## Run the offline demo

```bash
python scripts/run_demo_case.py --force
```

## Run the case study (reproducible bundle)

```bash
python scripts/run_case_study.py --mode offline --force
```

## Run the release audit (before opening a PR)

```bash
python scripts/release_audit.py --skip-pytest
```

This walks the repository, performs 14 static and lightweight
checks, and writes `RELEASE_AUDIT_REPORT.md`. A `fail` is a
blocker for the PR.

## Project structure

```
app/                    backend package (FastAPI, schemas, parsers, …)
frontend/               Streamlit app
scripts/                demo / case study / release audit runners
docs/                   architecture, development, safety, talk track, resume
tests/                  pytest suite (offline by default)
generated_projects/     git-ignored output of the code generator
docs/case_studies/generated/   git-ignored bundles
```

## How to add a `DatasetSpec`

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

## How to add an evaluator score item

1. Pick a name and a weight. The seven existing weights sum
   to 1.0, so the new weight is a rebalance of the existing
   ones.
2. Add `("new_dimension", weight)` to `DIMENSIONS` in
   `app/reproduction_evaluator.py`.
3. Write a private scorer that returns a `ScoreItem` (use
   `_score_*` as a template).
4. Append the call in `evaluate_reproduction_project`.
5. Add tests in `tests/test_reproduction_evaluator.py`.

## How to add a new extractor

1. Subclass `BasePaperExtractor` in `app/paper_extractor.py`.
2. Implement `extract(text) -> PaperInfo` and
   `extract_from_document(doc) -> PaperInfo`.
3. Register it in `get_extractor(name)`.
4. Add a test in `tests/test_extractor.py` that **does not**
   call any network — fabricate a `PaperDocument` and assert
   the `PaperInfo` fields.

## PR requirements

A pull request is mergeable when:

* [ ] `python -m pytest -q` is green.
* [ ] `python scripts/release_audit.py --skip-pytest` is green
      (or all `fail` items have an explicit waiver).
* [ ] No real network calls were made during testing. The
      default extractor is `MockPaperExtractor`.
* [ ] No real `claude` CLI invocations. Tests that need
      `claude_code_runner` use `auto_run=False` or
      monkeypatch the runner.
* [ ] No real HuggingFace dataset downloads. Tests that need
      the adapter install a fake `datasets` module via
      `monkeypatch.setitem(sys.modules, "datasets", ...)`.
* [ ] No API keys, no `.env` files, no real tokens. The
      release audit's secret scan must not flag the diff.
* [ ] `generated_projects/` is not committed. The git-ignore
      pattern already handles this.
* [ ] New public surface is documented in `docs/` and
      mentioned in `CHANGELOG.md` under "Unreleased".
* [ ] New code has tests. Aim for the same per-area
      coverage as the existing tests.

## Code style

* Type hints on public functions and dataclass fields.
* No multi-paragraph docstrings on private helpers — one
  line max if the intent is non-obvious.
* Prefer `Edit` over `Write` for changes to existing files.
* Do not refactor unrelated code in a feature PR. Keep
  diffs focused.

## Reporting security issues

Please **do not** open a public issue for security problems.
Email `security@example.invalid` (placeholder; see
`SECURITY.md`) or use GitHub's private vulnerability reporting.
See [`SECURITY.md`](SECURITY.md) for the full disclosure
policy.
