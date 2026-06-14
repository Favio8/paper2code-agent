# Safety

Paper2Code-Agent touches real networks, real subprocesses, and real
files. This document calls out the things you should never do, the
guardrails already in place, and the operator responsibilities that
remain.

## API keys

* **Never** commit `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `MINIMAX_API_KEY`, `MINIMAX_AUTH_TOKEN`, or any similar token.
* `.gitignore` already excludes `.env` and `.env.*`.
* The Claude Code runner strips these env vars from the spawned
  process as a defense in depth.
* Treat any key shown in a screenshot or log as compromised and
  rotate it.

## Claude Code runner

* `POST /claude-code/prepare` writes `prompts/claude_code_reproduce.md`
  and **does not** invoke any subprocess. Safe to call from
  automation.
* `POST /claude-code/run` with `auto_run=false` is equivalent to
  `/prepare` — also safe.
* `POST /claude-code/run` with `auto_run=true` spawns the local
  `claude` CLI. It is **opt-in** for a reason: the agent will read
  and write files inside the project directory.
* The prompt's hard rules forbid `git push`, deletion of user files,
  starting long-running services, downloading real datasets, and
  writing secrets. These are guidelines the agent is told to
  follow, not enforced kernel-level restrictions.

> If you expose the FastAPI app to a network you do not control,
> require auth, set `auto_run=false` permanently, or remove
> `/claude-code/run` from the public surface.

## arXiv fetcher

* Only `arxiv.org` and `export.arxiv.org` are accepted. Any other
  domain is rejected at the `normalize_arxiv_id` step.
* Path traversal (`../`, `..\`, leading `/`) is rejected.
* Downloads cap at 20 MiB; the stream is checked in real time, not
  just by `Content-Length`.
* PDFs are validated by magic bytes (`b"%PDF"` in the first 4 KB).
* The cache is written atomically (`.part` + `os.replace`) so a
  partial download never replaces a good one.
* The fetcher does not follow HTML redirects to other domains.

## HuggingFace datasets

* The generated project's default is `dataset.source: "toy"`.
* `use_huggingface` defaults to `false`. The generator never writes
  `true` for this flag.
* `src/dataset_registry.py` only lists the recognised
  `DatasetSpec`; it does not download anything itself.
* Switching to real data is a deliberate, manual operator action
  (edit `configs/default.yaml`, install `datasets`, then run).

## Generated projects

* `generated_projects/` is git-ignored except for `.gitkeep`.
* The generated code is a *skeleton* — review it before running on
  real data, especially the training and evaluation scripts.
* The smoke test (`pytest tests/test_smoke.py`) only depends on the
  toy dataset and never on the network.
* The reproduction score is heuristic. A high score does not mean
  the model is faithful to the paper.

## What we do not claim

* The mock extractor is **not** a faithful reader of arbitrary
  papers. It is a rule-based fallback meant for offline demos.
* The reproduction score is **not** a benchmark. It is a checklist
  for "is the skeleton in good shape".
* Paper2Code-Agent does **not** guarantee that it will reproduce a
  paper's reported metrics, even with a real LLM extractor and the
  real dataset.
* No OCR is performed on scanned PDFs. Image-only PDFs will fall
  back to whatever text PyMuPDF can extract (often empty).

## Out-of-scope task types (e.g. machine translation)

The MVP scaffold targets **text-classification** papers (TextCNN /
BiLSTM / Transformer-encoder / BERT-fallback). Other tasks —
machine translation, sequence transduction, question answering,
summarisation, ranking — are *recognised* by the extractor (so
`paper_info.task_type` is labelled correctly) but the generated
scaffold is a **simplified architecture demo** for the detected
model family, not a faithful reproduction of the paper's
metrics. Concretely:

* The extractor sets `task_type = "machine translation"` for
  papers that mention machine translation / seq2seq / WMT / BLEU
  / English-German / English-French, etc.
* The Reproduction Score adds an explicit out-of-scope warning to
  `reproduction_score.md`, `reproduction_score.json`, and the
  appended "Reproduction Score" section of
  `reproduction_report.md`. The total score is *not* capped — it
  still measures scaffold runnability — but the warning makes it
  clear that a high score does **not** imply BLEU alignment.
* The generated project never downloads the real benchmark
  (e.g. WMT 2014). It still defaults to `dataset.source: "toy"`.

This is why "Attention Is All You Need" (arXiv 1706.03762) is a
useful stress test — it exposes whether the system honestly
labels a famous paper as out-of-scope rather than faking a
BLEU-matching reproduction. See
[`case_studies/real_arxiv_case_template.md`](case_studies/real_arxiv_case_template.md)
for the operator notes.

## Title extraction from real arXiv PDFs

Real arXiv first pages are not clean: PyMuPDF can split the
Google / NeurIPS license / permission footer into several
adjacent lines, the title itself may be wrapped onto two lines,
and conference footers ("31st Conference on NeurIPS 2017, …")
sit *above* the actual title.  The title heuristic in
`app/section_parser.py` is **block-aware** and tries to:

* drop a license / permission / scholarly-use block as a unit
  (2-6 line sliding window),
* merge two-line titles such as "Attention Is" / "All You Need",
* reject common conference footers and proceedings markers.

It is still a heuristic. Operators running Paper2Code on real
PDFs should treat the extracted `PaperDocument.title` as a
**best guess** and verify it by eye for unfamiliar layouts.
Title extraction may still require manual verification on
papers where the layout does not match the patterns above
(two-column first pages, very wide conference banners, custom
publisher templates).

## Model detection priority (rule-based extractor)

The default `MockPaperExtractor` is rule-based, not an LLM. It
detects the paper's main `model_name` in a fixed priority:

1. **Title patterns** — unambiguous phrases (e.g. `"Convolutional
   Neural Networks for Sentence Classification"` → `TextCNN`,
   `"Attention Is All You Need"` → `Transformer`, `"BERT:
   Pre-training of Deep Bidirectional Transformers …"` → `BERT`).
2. **Primary text** — title + abstract + Method / Architecture /
   Experiments sections, where the paper describes its own model.
3. **Related Work / References** are weak fallback only. A bare
   BERT / Transformer / LSTM mention inside those sections does
   *not* flip the main `model_name`.

This means a Kim 2014 PDF whose Related Work cites BERT is still
detected as `TextCNN`, and a real BERT paper that mentions
related CNN / Transformer encoders is still detected as `BERT`.
The heuristic is conservative on purpose; operators should always
cross-check `paper_info.model_name` against the PDF for unfamiliar
real papers. See
[`case_studies/real_arxiv_case_template.md`](case_studies/real_arxiv_case_template.md)
for the operator notes.
