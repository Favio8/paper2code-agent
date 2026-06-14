# Demo Case Study

This demo runs the full Paper2Code-Agent pipeline **offline** — no
arXiv download, no real LLM, no Claude Code, no HuggingFace.

It is the canonical "show me it works" command and the one we use for
screencasts, talks, and resume screenshots.

## What it does

1. Read `examples/sample_paper_info.json` (a hand-written TextCNN
   paper, modeled after Kim 2014).
2. Validate it as a `PaperInfo`.
3. Generate a runnable PyTorch project under
   `generated_projects/demo_textcnn_reproduction/`.
4. Write `paper_info.json` and `reproduction_report.md`.
5. Run the generated project's smoke test (`pytest tests/test_smoke.py`).
6. Run the generated project's training script
   (`python -m src.train --config configs/default.yaml`).
7. Run the generated project's evaluation script
   (`python -m src.evaluate --config configs/default.yaml`).
8. Run the offline `reproduction_evaluator` and write
   `reproduction_score.json` + `reproduction_score.md`.
9. Append a `## Reproduction Score` section to the report.
10. Print a step-by-step summary.

## How to run

```bash
python scripts/run_demo_case.py --force
```

Useful flags:

```bash
# Skip smoke / train / evaluate, just generate + score (fastest)
python scripts/run_demo_case.py --force --skip-runtime

# Pick a different output directory
python scripts/run_demo_case.py --output generated_projects/textcnn_demo --force

# Increase the per-subprocess timeout (default 180s)
python scripts/run_demo_case.py --force --timeout 600
```

## Expected output (excerpt)

```text
[OK ] parse_sample           rc=  0 (  0.12s)
[OK ] generate_project       rc=  0 (  0.03s)
[OK ] smoke_test             rc=  0 (  6.77s)
[OK ] train                  rc=  0 (  4.31s)
[OK ] evaluate               rc=  0 (  2.36s)
[OK ] reproduction_score     rc=  0 (  0.00s)
        total=0.88 grade=A
OVERALL: OK
```

The exact score varies with the phase, but on a clean tree the
TextCNN demo lands in grade A or B.

## Files written by the demo

```
generated_projects/demo_textcnn_reproduction/
├── README.md
├── paper_info.json
├── reproduction_plan.md
├── reproduction_report.md          # appended with ## Reproduction Score
├── reproduction_score.json         # machine-readable
├── reproduction_score.md           # human-readable
├── demo_case_summary.json          # the demo's own step log
├── configs/default.yaml
├── src/{model,dataset,train,evaluate,...}.py
├── tests/test_smoke.py
└── ...
```

## Why this demo?

* It exercises every stage of the pipeline that has a unit test.
* It uses the offline mock extractor, so reviewers can run it
  without API keys.
* The generated project itself passes `pytest tests/test_smoke.py`
  and a tiny training loop in under 30 seconds on CPU.
* The reproduction score gives a single number you can put in a
  slide.

## Recording a screencast

A reliable script for a 3-minute demo:

1. Show `examples/sample_paper_info.json` (≈10s).
2. Show the generated project's `src/model.py` and
   `src/dataset.py` (≈20s).
3. Run `python scripts/run_demo_case.py --force` and show the
   "OK / OK / OK / OK / OK" output (≈30s).
4. Open `reproduction_score.md` and scroll to the per-dimension
   evidence (≈30s).
5. Open `reproduction_report.md` and point at the
   `## Reproduction Score` section (≈20s).
6. (Optional) open the Streamlit UI, click
   **Score reproduction**, and show the table (≈30s).

## Limitations of the demo

* `examples/sample_paper_info.json` is hand-written. The real flow
  parses a PDF (via `pdf_parser`) or downloads from arXiv (via
  `arxiv_fetcher`).
* The score is heuristic, not metric-aligned. A score of "A" means
  the skeleton is structurally sound, not that we hit the paper's
  numbers.
* The toy dataset is 10 in-memory rows. Real training would need
  `dataset.source: "huggingface"` and `pip install datasets`.
