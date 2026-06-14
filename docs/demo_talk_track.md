# Paper2Code-Agent · Demo Talk Track

A 3–5 minute project narration suitable for a course demo, a
thesis defence, a resume project walkthrough, or a short screencast.
Tone: plain, accurate, and **honest about limitations**.

---

## 0. Setup (≈30s, before the audience arrives)

1. Backend: `uvicorn app.main:app --reload`
2. Frontend: `streamlit run frontend/streamlit_app.py`
3. Pre-run the offline case study:
   ```bash
   python scripts/run_case_study.py --mode offline --force
   ```
4. Open the bundle:
   `docs/case_studies/generated/offline_textcnn/reproduction_score.md`

If you want a real-paper demo, also pre-stage:
   ```bash
   python scripts/run_case_study.py \
     --mode arxiv --arxiv-id 1408.5882 --allow-network --force
   ```

---

## 1. Problem (≈30s)

> "Reading an AI paper and re-implementing it in PyTorch is hard,
> repetitive, and time-consuming. The bottleneck is not the math —
> it is the boilerplate: parsing the PDF, finding the model
> architecture, finding the dataset, building a train loop, wiring
> up evaluation, and deciding whether what you built is actually
> faithful to the paper."

> "Paper2Code-Agent is a semi-automatic **scaffold** generator. It
> does not claim to fully reproduce any paper; it produces a
> runnable PyTorch skeleton plus a **Reproduction Score** that
> tells you how complete the skeleton is."

---

## 2. Motivation (≈30s)

> "Most existing tools either (a) just summarise a paper, or
> (b) try to fully reproduce a paper end-to-end with an LLM
> agent. We picked the middle ground: **structure the
> paper → structure the code → score the result**. The
> structure is explicit (a `PaperInfo` pydantic model); the code
> is a real PyTorch project, not a notebook; the score is a
> deterministic checklist, not a benchmark."

> "The current MVP focuses on **NLP text classification** papers
> (TextCNN, BiLSTM, vanilla Transformer, BERT-fallback). Other
> domains get a generic PyTorch skeleton and a clear note in the
> report."

---

## 3. System architecture (≈45s)

Open the Mermaid diagram in the README.

> "There are eight building blocks. The PDF parser and the
> section-aware parser turn a PDF into a structured
> `PaperDocument`. The paper extractor turns that into a
> `PaperInfo`. The code generator turns that into a runnable
> PyTorch project. The dataset adapter is optional and defaults
> to a toy in-memory dataset — never a real download. The Claude
> Code runner is local-only and opt-in: it only writes a prompt
> unless the user explicitly asks for `auto_run=true`."

> "The reproduction evaluator is the new piece in Phase 7. It
> looks at the generated project, runs the smoke test, runs train
> and evaluate, and produces a single grade A–F. Everything is
> offline by default; no LLM is called during evaluation."

---

## 4. Live demo workflow (≈60s)

```bash
# 1) Show the input
cat examples/sample_paper_info.json
```

> "We start with a structured PaperInfo. In a real run, this
> comes from parsing a PDF or downloading an arXiv paper."

```bash
# 2) Run the offline case study
python scripts/run_case_study.py --mode offline --force
```

> "The case study runner produces a full bundle: the project, a
> reproduction report, a reproduction score, and a run log."

```bash
# 3) Open the score
code docs/case_studies/generated/offline_textcnn/reproduction_score.md
```

> "Seven weighted dimensions, a single grade. The total is
> 0.88, grade A. The dimensions check the obvious things: is
> the project complete, is the PaperInfo filled, is the code
> wired up, does the smoke test pass, do train and evaluate
> run."

(Optional, advanced)

```bash
# 4) Show the real-paper case
python scripts/run_case_study.py \
  --mode arxiv --arxiv-id 1408.5882 --allow-network --force
```

> "Same script, different mode. We add `--allow-network` to opt
> into the arXiv download. The default extractor is still
> `mock`."

---

## 5. Reproduction Score (≈30s)

> "The score is heuristic, not metric-aligned. A grade of A
> means **the skeleton is structurally sound**; it does **not**
> mean we hit the paper's reported numbers. That's a deliberate
> choice: the MVP trains on toy data for a couple of epochs.
> A future phase could add a `metric_distance` dimension on top
> of a real training run that writes metrics to disk."

---

## 6. Safety and limitations (≈30s)

> "Three things you should always mention:"

1. "The current MVP focuses on **NLP text classification**. Other
   domains get a generic PyTorch skeleton."
2. "The Claude Code runner is **local-only** and **opt-in**.
   `auto_run` defaults to `false`. The prompt has hard rules
   against pushing, deleting user files, or starting long-running
   services."
3. "Real datasets are **disabled by default**. Switching to
   `dataset.source: \"huggingface\"` is a deliberate operator
   action."

> "We do not call real arXiv, real LLMs, or real Claude Code in
> CI. The CI workflow runs pytest with `PAPER2CODE_EXTRACTOR=mock`
> on Python 3.10 and 3.11, and the offline demo passes."

---

## 7. Future work (≈15s)

> "Three things I would do next: (1) a real LLM extractor behind
> a clean interface; (2) metric-aligned scoring that reads
> training metrics from disk; (3) a wider task coverage — at
> least sequence labelling and small CV tasks."

---

## Total runtime

≈ 3–4 minutes, depending on how much of the live demo you
include. Stretch to 5 minutes by walking through
`reproduction_score.md` per dimension.
