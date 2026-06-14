# Offline TextCNN Case Study

This is the **default** case study. It runs **fully offline** — no
arXiv, no LLM, no Claude Code, no HuggingFace — and is the
recommended starting point for any demo, screencast, or talk.

## 1. Case overview

* **Paper (fictional / hand-written for the demo)** —
  "Convolutional Neural Networks for Sentence Classification",
  modeled after Kim (2014) TextCNN.
* **Mode** — `offline` (no network).
* **Extractor** — `MockPaperExtractor` (rule-based, deterministic).
* **Dataset** — built-in 10-row toy in-memory dataset.
* **What the case demonstrates** — that the Paper2Code pipeline
  (PaperInfo → PyTorch scaffold → smoke test → train → evaluate →
  reproduction score) is runnable end-to-end with **no external
  services**.

## 2. Why this case is offline and reproducible

The input is `examples/sample_paper_info.json`, a hand-curated JSON
file. It is not produced by parsing a real PDF. That makes the case:

* **Deterministic** — the same `paper_info.json` always yields the
  same generated project.
* **Self-contained** — no API keys, no internet, no GPU.
* **Fast** — the full pipeline (smoke + train + evaluate + score)
  finishes in about 15 seconds on a CPU-only laptop.
* **Honest** — the input is a structured `PaperInfo`, not "an
  arbitrary PDF". This case demonstrates the workflow, not the
  realism of the extractor.

## 3. Input PaperInfo

```json
{
  "title": "Convolutional Neural Networks for Sentence Classification",
  "model_name": "TextCNN",
  "task_type": "text classification",
  "domain": "nlp",
  "dataset": ["MR", "SST-2"],
  "optimizer": "adam",
  "batch_size": 32,
  "epochs": 5,
  "learning_rate": 0.001
}
```

See `examples/sample_paper_info.json` for the full file.

## 4. Generated project structure

```
generated_projects/case_study_textcnn_reproduction/
├── README.md
├── paper_info.json
├── configs/default.yaml
├── data/README.md
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── dataset.py
│   ├── dataset_registry.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── tests/test_smoke.py
├── reproduction_plan.md
├── reproduction_report.md
├── reproduction_score.json
├── reproduction_score.md
└── ...
```

## 5. Dataset mode

* `dataset.source: "toy"` (default)
* `dataset.use_huggingface: false`
* `ToyTextDataset` in `src/dataset.py` — 10 hand-written samples.

The `src/dataset_registry.py` is populated with the matched spec
(SST-2 → `glue` / `sst2`) so the project is one config edit away
from running on the real benchmark.

## 6. Runtime checks

| Step | Command | Result |
| --- | --- | --- |
| parse_sample | `python -c 'import json, sys; ...'` | OK |
| generate_project | (in-process) | OK |
| smoke_test | `pytest tests/test_smoke.py -q` | OK (3 passed) |
| train | `python -m src.train --config configs/default.yaml` | OK (loss converged) |
| evaluate | `python -m src.evaluate --config configs/default.yaml --checkpoint checkpoints/model.pt` | OK |
| reproduction_score | in-process | OK (0.88, grade A) |

## 7. Reproduction Score

The seven-dimension score produced by
`app/reproduction_evaluator.py`. Typical values for the offline
TextCNN case on a clean tree:

| Dimension | Score | Weight | Passed |
| --- | ---: | ---: | :---: |
| `project_structure` | 1.00 | 0.15 | yes |
| `paperinfo_coverage` | 1.00 | 0.20 | yes |
| `code_component` | ≈1.00 | 0.15 | yes |
| `architecture_align` | ≥0.50 | 0.15 | yes |
| `dataset_adapter` | ≥0.50 | 0.10 | yes |
| `runtime_smoke` | 1.00 | 0.15 | yes |
| `readiness` | ≥0.50 | 0.10 | yes |
| **Total** | **≈0.88** | — | **A** |

The exact total fluctuates with the version of `code_generator.py`
and the dimensions; on a clean tree it lands in **grade A**.

## 8. What the score means

The reproduction score is a **structural heuristic**. It checks
that the project is runnable, that the PaperInfo is non-empty, and
that the generated code contains the expected components. It does
**not** compare the model accuracy against the original paper.

A grade of A means the skeleton is sound. It does **not** mean we
reproduced Kim (2014)'s reported numbers on MR / SST-2.

## 9. Limitations

* The mock extractor cannot recover hyper-parameters that are not
  pre-baked in the JSON.
* Training runs for `epochs=2` on toy data — orders of magnitude
  smaller than the original paper.
* The model architecture is the standard TextCNN skeleton; the
  original paper uses a slightly different pre-processing pipeline
  (e.g. multiple-runs, channel initialisation, etc.) which is not
  reproduced.

## 10. How to reproduce this case

```bash
python scripts/run_case_study.py --mode offline --force
```

Expected output (truncated):

```text
[OK ] parse_sample           rc=  0 (  0.00s)
[OK ] generate_project       rc=  0 (  0.07s)
[OK ] smoke_test             rc=  0 (  7.65s)
[OK ] train                  rc=  0 (  4.01s)
[OK ] evaluate               rc=  0 (  3.18s)
[OK ] reproduction_score     rc=  0 (  0.00s)
        total=0.88 grade=A
OVERALL: OK
```

Bundle path: `docs/case_studies/generated/offline_textcnn/`.

## Disclaimer

> This case does not claim to reproduce the original TextCNN paper
> metrics. It demonstrates the Paper2Code workflow using a
> structured PaperInfo example. The generated project uses toy
> data by default. See [`../safety.md`](../safety.md) for the
> full list of caveats.
