# Resume / CV Bullets · Paper2Code-Agent

Suggested descriptions for a one-page resume, a personal site, or
a portfolio. Pick the bullets that match the role you are
applying for; do **not** claim that the project fully reproduces
arbitrary papers.

---

## Chinese Resume Version

1. 设计并实现 Paper2Code-Agent：一个面向 AI 论文复现的**半自动**
   Agentic 工程系统，支持从 PDF / arXiv 中抽取论文结构
   （title / abstract / sections / hyperparameters），生成
   PyTorch 复现骨架（TextCNN / BiLSTM / Transformer），并通过
   七维加权 **Reproduction Score** 评估代码可运行性与复现
   覆盖度。

2. 在 FastAPI + Streamlit 中实现端到端 Pipeline：包含 PDF
   解析、Section-aware 抽取、PyTorch 项目骨架生成、可选
   HuggingFace 数据集适配、Claude Code 二次修复 Runner、离线
   Reproduction Score 评估器；提供 Docker / docker-compose
   一键部署，以及 GitHub Actions CI 在 Python 3.10/3.11 上自动
   跑 pytest。

3. 重构 Claude Code 调用为"先写 prompt，再 opt-in 执行"
   工作流：通过 `shell=False` 子进程、redact 敏感串、cwd 限定
   到项目目录、prompt 硬规则（禁止 `git push` / 删除用户文件 /
   启动长跑服务）实现安全的本地 Agent 调用，便于在公共网络
   上展示。

4. 实现离线 Reproduction Score 评估器：覆盖项目结构、
   PaperInfo 字段完整度、代码组件、架构对齐、数据集适配、
   pytest smoke test、train / evaluate readiness 七个维度，生成
   `reproduction_score.{json,md}`，并自动追加到
   `reproduction_report.md`，支持 FastAPI 与 Streamlit 双向
   展示。

5. 维护包含 240+ pytest 的离线测试套件：覆盖 PDF 解析、抽取、
   代码生成、报告、Claude Code Runner、arXiv fetcher、HuggingFace
   适配、Reproduction Evaluator 与产品化文件；CI 默认
   `PAPER2CODE_EXTRACTOR=mock`，**不真实**联网、不真实调用
   LLM / Claude Code / HuggingFace，确保演示可重现。

---

## English Resume Version

1. Designed and shipped **Paper2Code-Agent**, a semi-automatic
   agentic engineering system for AI paper reproduction. It
   ingests a PDF or arXiv id, extracts a structured
   `PaperInfo`, generates a runnable PyTorch reproduction
   scaffold (TextCNN / BiLSTM / Transformer / BERT-fallback),
   and scores the result with a 7-dimension weighted
   **Reproduction Score** that combines file structure, code
   components, architecture alignment, dataset adapter
   presence, and runtime checks.

2. Built the end-to-end pipeline on FastAPI + Streamlit, with
   a section-aware PDF parser, a pluggable paper extractor
   (default offline `MockPaperExtractor`), an opt-in
   HuggingFace dataset adapter, a local-only Claude Code
   reproduction runner, and an offline reproduction
   evaluator. Shipped with Docker / docker-compose, GitHub
   Actions CI on Python 3.10 and 3.11, and a one-command
   offline demo (`python scripts/run_case_study.py --mode
   offline --force`).

3. Hardened the Claude Code integration as a **prompt-first,
   opt-in execution** workflow: `shell=False` subprocess,
   secret redaction, `cwd` pinned to the project directory,
   and hard rules in the prompt (no `git push`, no deleting
   user files, no long-running services, no real dataset
   download). The default `auto_run=false` keeps the system
   safe to expose on a developer laptop.

4. Implemented the offline **Reproduction Score** evaluator
   with seven weighted dimensions, persisting
   `reproduction_score.json` and `reproduction_score.md`,
   and appending a `## Reproduction Score` section to
   `reproduction_report.md`. Exposed it through
   `POST /evaluate-reproduction` and a Streamlit panel that
   also supports caching via `GET /evaluate-reproduction/latest`.

5. Maintained a 240+ test pytest suite that is **fully
   offline**: no real arXiv, no real LLM, no real Claude Code,
   no real HuggingFace. Tests cover PDF parsing, section-aware
   extraction, the HuggingFace adapter, the reproduction
   evaluator, the API surface, and the productization
   artefacts (Dockerfile, compose, CI, docs). CI runs
   `pytest -q` on every push with `PAPER2CODE_EXTRACTOR=mock`.

---

## Tailoring for different roles

* **ML / AI Engineer** — emphasise bullets 1, 2, 4.
* **Agent / Tooling Engineer** — emphasise bullets 2, 3, 4.
* **Backend / Platform Engineer** — emphasise bullets 2, 3, 5.
* **Research Engineer** — emphasise bullets 1, 4; mention
  `docs/case_studies/` as the reproducible artefact set.

## Anti-claims checklist (do **not** say)

* "Paper2Code-Agent **fully reproduces** any AI paper." — no,
  it produces a runnable skeleton and a structural score.
* "Paper2Code-Agent uses **real LLM APIs by default**." — no,
  the default extractor is offline and rule-based.
* "Paper2Code-Agent **automatically runs Claude Code on the
  server**." — no, `auto_run` defaults to `false` and the
  runner is local.
