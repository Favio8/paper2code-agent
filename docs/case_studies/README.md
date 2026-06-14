# Case Studies

This directory contains the canonical, *reproducible* case studies
that ship with Paper2Code-Agent. Each case study is a small bundle
of artefacts you can cite in a paper, a talk, a screencast, or a
resume.

| Case study | Mode | Network | Use it for |
| --- | --- | --- | --- |
| [Offline TextCNN Case Study](offline_textcnn_case.md) | `offline` | No | Default demo. Runs anywhere, no API keys. |
| [Real arXiv Case Study Template](real_arxiv_case_template.md) | `arxiv` | Yes (opt-in) | When you want to talk about a specific paper. |
| [Real-World Sanity Checks](real_world_sanity_checks.md) | `arxiv` | Yes (opt-in) | Cite-able summary of the Kim 2014 + Vaswani 2017 runs that ship with v0.1.0. |

The bundles produced by each case study live under
`docs/case_studies/generated/` and are **git-ignored** — they
contain potentially large generated code. Regenerate them at any
time with the `scripts/run_case_study.py` command shown in each
case study.

## Layout of a generated case study bundle

```
docs/case_studies/generated/<name>/
├── case_summary.json      # machine-readable summary of the run
├── paper_info.json        # the PaperInfo used / extracted
├── reproduction_plan.md   # plan produced by the code generator
├── reproduction_report.md # the final markdown report
├── reproduction_score.json
├── reproduction_score.md
└── run_log.md             # the per-step run log
```

## Why the bundles are git-ignored

* They contain a copy of the generated project skeleton.
* They are reproducible from `examples/sample_paper_info.json`
  (offline) or an arXiv id (arxiv), so there is no information
  loss in ignoring them.
* The `run_log.md` redacts anything that looks like a secret
  before writing, but keeping it out of git is a defense in depth.

See the [Safety document](../safety.md) for the full list of
guardrails.
