# Real-World Sanity Checks

This document records the two real arXiv papers that were run
through Paper2Code-Agent end-to-end (PDF download → section-aware
parser → `MockPaperExtractor` → code generator → smoke test →
heuristic Reproduction Score) as part of the v0.1.0 release
sanity sweep.

It is a **summary** for the open-source README and for talks /
papers that want to cite the run. The full per-step bundles
(`paper_info.json`, `reproduction_score.json`,
`reproduction_report.md`, …) are written under
`docs/case_studies/generated/arxiv_<id>/` and are **git-ignored**
on purpose — see [Case Studies README](README.md#why-the-bundles-are-git-ignored).

## What this is, and what it isn't

* The numbers below are the **heuristic Reproduction Score** that
  ships with Paper2Code-Agent. They are a structural checklist —
  *do the generated files exist, do imports resolve, does the
  smoke test pass, does `paper_info.json` cover the canonical
  fields.* They are **not** the BLEU / accuracy reported in the
  original papers.
* The default extractor is `MockPaperExtractor` (rule-based,
  offline, no API key). Configure `PAPER2CODE_EXTRACTOR=claude`
  and an LLM key to plug a real extractor in.
* Real datasets (WMT 2014, MR / SST / TREC, …) are **not**
  downloaded. Every generated project still defaults to
  `dataset.source: "toy"` and a `use_huggingface: false` flag.
* Claude Code is **not** auto-invoked. `/claude-code/prepare`
  writes a prompt file; `/claude-code/run` with
  `auto_run=true` is an explicit, opt-in operator action.
* The two arXiv PDFs themselves are downloaded to
  `.cache/arxiv/<id>.pdf` and are **git-ignored**.

See [`../safety.md`](../safety.md) for the full disclaimer.

## Reproducing these checks

Both runs use the same opt-in network command:

```bash
python scripts/run_case_study.py \
  --mode arxiv \
  --arxiv-id <ID> \
  --allow-network \
  --force
```

`--allow-network` is mandatory; the script refuses to call
arxiv.org without it. `--force` re-extracts even when the cache
already has a copy.

The script writes the full bundle to
`docs/case_studies/generated/arxiv_<id>/`. That directory is
git-ignored.

---

## 1. Kim 2014 — TextCNN

* **arXiv id**: [`1408.5882`](https://arxiv.org/abs/1408.5882)
* **Title**: *Convolutional Neural Networks for Sentence
  Classification*
* **Detected model**: `TextCNN`
* **Detected task**: `text classification`
* **Detected dataset**: `MR, SST, SST-2, TREC`
* **Detected metrics**: `accuracy`
* **Reproduction Score**: **0.86** (grade **A**)
* **Scope note**: ✅ *Within the current NLP text classification
  MVP scope.* The generated project is a runnable CNN-based
  sentence classifier with embeddings, 1D convolutions,
  max-over-time pooling, dropout, and a linear classifier —
  the canonical Kim 2014 architecture, simplified.

The pre-fix run of the same paper scored 0.84 / B with
`model_name = "BERT"`, which is the regression this sanity
check guards against: a Kim 2014 PDF whose Related Work / later
references mention BERT should still resolve to `TextCNN`, not
`BERT`. After the model-detection priority fix in
`app/paper_extractor.py`, it does.

## 2. Vaswani 2017 — Transformer ("Attention Is All You Need")

* **arXiv id**: [`1706.03762`](https://arxiv.org/abs/1706.03762)
* **Title**: *Attention Is All You Need*
* **Detected model**: `Transformer`
* **Detected task**: `machine translation`
* **Detected dataset**: `WMT 2014 English-German`
* **Detected metrics**: `BLEU, accuracy`
* **Reproduction Score**: **0.82** (grade **B**)
* **Scope note**: ⚠️ *Outside current text-classification MVP
  scope.* The generated project is a runnable Transformer
  encoder scaffold with token + positional embedding,
  multi-head self-attention, and a linear classifier head. It
  is **not** a faithful WMT 2014 / BLEU reproduction — the
  score is a structural heuristic, the dataset is still the
  toy in-memory set, and the evaluator appends an explicit
  out-of-scope warning to both `reproduction_score.md` and
  `reproduction_report.md`.

This is the canonical "stress test" paper. A high score on it
would be suspicious; a moderate score with an out-of-scope
warning is the honest answer.

---

## Why the full bundles are not committed

Generated artefacts under `docs/case_studies/generated/` are
git-ignored on purpose:

* They contain a copy of the generated PyTorch project skeleton
  (potentially large).
* They are fully reproducible from a public arXiv id and the
  open-source code in this repo, so ignoring them costs no
  information.
* The script redacts anything that looks like a secret before
  writing `run_log.md`, but keeping the bundles out of git is a
  defence in depth.

The two summaries above are the durable, cite-able artefact. If
you need the full bundle, re-run the command shown in
"Reproducing these checks".

## Related documents

* [`real_arxiv_case_template.md`](real_arxiv_case_template.md) —
  operator notes for the arXiv mode in general.
* [`offline_textcnn_case.md`](offline_textcnn_case.md) — the
  default, no-network demo (a `PaperInfo` for an imagined Kim
  2014 reproduction).
* [`../safety.md`](../safety.md) — full list of guardrails.
