# Real arXiv Case Study Template

This is the **opt-in network** case study. It uses
`app.arxiv_fetcher` to download a real arXiv PDF, runs the
section-aware parser, extracts `PaperInfo`, generates a PyTorch
project, and scores it — exactly the path a real user would walk
through.

> **This case is not run automatically.** It is documented as a
> template; the operator decides when to invoke it.

## When to use this case

* You want to demo Paper2Code on a specific real paper.
* You are recording a screencast that should look like a
  "real-world" workflow.
* You want to sanity-check that the pipeline survives real PDF
  layouts (two-column, equations, tables, …).

## How to run

```bash
python scripts/run_case_study.py \
  --mode arxiv \
  --arxiv-id 1408.5882 \
  --allow-network \
  --force
```

Replace `1408.5882` with the arXiv id of your choice (old or new
format both work, see [arxiv input format](../demo_case_study.md#arxiv-url--id-input)).
The script **requires** `--allow-network` — without it, it refuses
to run with the message:

> `arxiv mode requires --allow-network. Re-run with --mode arxiv --allow-network --force.`

This is a deliberate, defence-in-depth guard against accidental
network calls in CI or during automated demos.

## What it does

1. Normalises the arXiv id (rejects non-arXiv domains and path
   traversal).
2. Downloads the PDF via `arxiv_fetcher.download_arxiv_pdf`
   (with on-disk cache).
3. Parses it with the **section-aware** parser
   (`extract_paper_document_from_pdf`) — title / abstract /
   sections / tables / candidate hyperparameters.
4. Extracts `PaperInfo` with the **mock** extractor
   (`MockPaperExtractor`). No LLM, no API key.
5. Generates a PyTorch project under
   `generated_projects/case_study_<arxiv_id>_reproduction/`.
6. Runs the smoke test (if the project has one).
7. Runs the offline reproduction evaluator.
8. Copies `paper_info.json`, `reproduction_plan.md`,
   `reproduction_report.md`, `reproduction_score.{json,md}`,
   and writes `run_log.md` to
   `docs/case_studies/generated/arxiv_<arxiv_id>/`.

## What it does NOT do

* It does **not** invoke Claude Code automatically. You can run
  `POST /claude-code/prepare` afterwards if you want a prompt.
* It does **not** switch `dataset.source` away from `"toy"`.
* It does **not** install or call the `datasets` library.
* It does **not** guarantee that the generated project will hit
  the original paper's metrics.
* It does **not** require any API key. The mock extractor is
  deterministic and offline.

## Operator checklist

* [ ] arXiv PDF downloaded (cached under `.cache/arxiv/`)
* [ ] `PaperDocument` parsed (title / abstract / sections
      present)
* [ ] `PaperInfo` extracted (model_name, dataset, task_type,
      …)
* [ ] PyTorch scaffold generated under
      `generated_projects/case_study_<id>_reproduction/`
* [ ] `paper_info.json` exists at the project root
* [ ] `reproduction_report.md` includes a `## Parser Evidence`
      section (section-aware mode)
* [ ] `reproduction_score.{json,md}` written
* [ ] Bundle copied to
      `docs/case_studies/generated/arxiv_<id>/`
* [ ] `run_log.md` shows all green

Optionally, after the script:

* [ ] `curl -X POST http://127.0.0.1:8000/claude-code/prepare -d '{"project_dir": "..."}'`
* [ ] `curl -X POST http://127.0.0.1:8000/evaluate-reproduction -d '{"project_dir": "...", "run_tests": false, "run_train": false, "run_evaluate": false}'`

## Recommended arXiv ids for a demo

These ids are publicly available on arXiv, the corresponding
papers are well-known, and the mock extractor usually finds a
recognisable `model_name`:

| arXiv id | Paper | Why pick it |
| --- | --- | --- |
| `1408.5882` | TextCNN (Kim 2014) | Closest to the offline demo. |
| `1502.01710` | Vinyals 2015 (seq2seq) | Generates a generic skeleton. |
| `1706.03762` | Transformer (Vaswani 2017) | Recognised by the model_name match. **Stress test:** the paper is machine translation, which is outside the text-classification MVP. The Reproduction Score will include an explicit out-of-scope warning; do **not** interpret a high score as BLEU alignment. |
| `1810.04805` | BERT (Devlin 2019) | Falls back to a small embedding skeleton. |

## Disclaimer

> This case accesses arxiv.org. The default extractor is still
> `MockPaperExtractor`; configure `PAPER2CODE_EXTRACTOR` and a real
> LLM API key to use a stronger extractor. Claude Code is not
> auto-invoked. Real datasets are not downloaded. The reproduction
> score is a structural heuristic, not a metric comparison. See
> [`../safety.md`](../safety.md).

## Model detection priority (rule-based extractor)

The default `MockPaperExtractor` is rule-based, not an LLM, and it
walks the paper in a fixed order:

1. **Title patterns** — unambiguous phrases such as
   `"Convolutional Neural Networks for Sentence Classification"`,
   `"Attention Is All You Need"`, or `"BERT: Pre-training of Deep
   Bidirectional Transformers …"` resolve directly to `TextCNN`,
   `Transformer`, or `BERT`.
2. **Primary text** — title + abstract + Method / Architecture /
   Experiments sections. This is where the paper describes its own
   model.
3. **Related Work / References** are consulted only as a weak
   fallback. A bare BERT / Transformer / LSTM mention inside those
   sections does *not* flip the main `model_name`.

Concretely, this means a real Kim 2014 ("Convolutional Neural
Networks for Sentence Classification") PDF whose Related Work
section happens to cite BERT is correctly detected as `TextCNN`,
not as `BERT`. The opposite is also true: a real BERT paper whose
body talks about related CNN / Transformer encoders still resolves
to `BERT` because the title and abstract carry the unambiguous
`"BERT: Pre-training of …"` cue.

The heuristic is intentionally conservative. Users running
Paper2Code on unfamiliar real papers should always cross-check the
extracted `paper_info.model_name` against the PDF. See
[`../safety.md`](../safety.md) for the broader disclaimer.

## Expected parser output for arXiv 1706.03762

After the block-aware title fix in `app/section_parser.py`, the
real arXiv 1706.03762 ("Attention Is All You Need") PDF should
parse into roughly:

* `title`: `Attention Is All You Need`
  (the Google license footer is dropped as a block, the
  NeurIPS / first-page footer is rejected, the wrapped
  "Attention Is" / "All You Need" case still passes when the
  layout uses a single full-width line)
* `task_type`: `machine translation`
* `model_name`: `Transformer`
* `dataset`: `["WMT 2014 English-German", …]`
* `metrics`: `["BLEU", "accuracy"]`
* `reproduction_score.{md,json}`: a top-of-file
  `> ⚠️ Out-of-scope warning` block, plus a recommendation
  noting that the score measures scaffold runnability, not
  BLEU alignment.

## Expected parser output for arXiv 1408.5882 (Kim 2014 TextCNN)

After the model-detection priority fix in
`app/paper_extractor.py`, the real arXiv 1408.5882 PDF
("Convolutional Neural Networks for Sentence Classification")
should resolve to roughly:

* `title`: `Convolutional Neural Networks for Sentence Classification`
* `task_type`: `text classification`
* `model_name`: `TextCNN`  *(not `BERT`, even if the paper's
  Related Work / later references mention BERT or Transformer.)*
* `dataset`: `["MR", "SST", "SST-2", "TREC", …]`
* `metrics`: `["accuracy"]`
* `reproduction_score.{md,json}`: no out-of-scope warning, since
  text classification is the supported MVP scope.

The block-aware title heuristic is not infallible — it is a
**best guess**. Operators should always cross-check the
extracted title against the PDF first page.
