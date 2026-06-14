# GitHub Publish Checklist (v0.1.0)

Last-mile checklist for cutting the v0.1.0 release on GitHub. Every
item below is **operator work** — it is not run by an automated
script. Use it as a literal to-do list.

> **No real work is performed by the project itself.** Nothing in
> this repo pushes to GitHub, creates a release, or calls out to
> the network. The operator runs these commands locally.

## 1. Create the GitHub repository

* [ ] Owner: `Alex-Walker` (or your org).
* [ ] Name: `paper2code-agent` (see [`github_metadata.md`](github_metadata.md)).
* [ ] Visibility: **Public**.
* [ ] Initialize with: **nothing** — no README, no .gitignore, no
      license. We bring our own.
* [ ] Default branch: `main`.

## 2. Set the repo description and topics

* [ ] Description (from `docs/github_metadata.md`):

  > AI paper reproduction assistant that turns PDF/arXiv papers
  > into runnable PyTorch scaffolds and evaluates reproduction
  > quality.

* [ ] Topics: `ai`, `llm`, `paper-reproduction`, `pytorch`,
      `fastapi`, `streamlit`, `claude-code`, `arxiv`,
      `huggingface`, `research-tools`, `agentic-ai`,
      `machine-learning`.

* [ ] Website (optional): leave blank for v0.1.0.

## 3. Confirm the license is correct

* [ ] `LICENSE` is at the repo root and contains the MIT text.
* [ ] GitHub picks the license up automatically once `LICENSE` is
      on `main`.
* [ ] Copyright line is `Copyright (c) 2026 Alex Walker` and the
      year matches `VERSION` (0.1.0 → 2026).

## 4. Confirm the README renders correctly on the first visit

* [ ] `README.md` shows the one-liner at the top.
* [ ] The Mermaid `flowchart TD` block renders. (GitHub renders
      Mermaid natively.)
* [ ] All relative links (`docs/architecture.md`, `LICENSE`,
      `scripts/release_audit.py`, etc.) resolve to files that
      exist on `main`.
* [ ] Code blocks have a language tag (`bash`, `python`).
* [ ] No `localhost` URLs leak into the rendered README.

## 5. Confirm Mermaid + CI badges (optional)

* [ ] (Optional) Add a CI status badge once the workflow has run
      at least once on `main`.
* [ ] (Optional) Add a "Made with …" / "License: MIT" badge.

## 6. Confirm CI runs green on first push

* [ ] `.github/workflows/ci.yml` is in place.
* [ ] `PAPER2CODE_EXTRACTOR=mock` is set in the workflow env.
* [ ] Python matrix is `3.10` and `3.11`.
* [ ] `pytest -q` exits 0 on both.
* [ ] No real API keys are present in the workflow YAML or in
      repository secrets.

## 7. Confirm the heavy / sensitive directories are NOT committed

* [ ] `git ls-files | grep '^generated_projects/'` returns nothing
      (the `.gitkeep` is the only tracked file inside).
* [ ] `git ls-files | grep '^\.cache/'` returns nothing.
* [ ] `git ls-files | grep '^docs/case_studies/generated/'` returns
      nothing.
* [ ] `git ls-files | grep '^uploads/'` returns nothing.
* [ ] `git ls-files | grep '^release_audit.json$'` returns nothing.
* [ ] No `.env`, no `.env.example` containing real keys. The
      release audit's secret scan is the source of truth here.

## 8. Create the v0.1.0 tag

```bash
git checkout main
git pull
git tag -a v0.1.0 -m "Paper2Code-Agent v0.1.0"
git push origin v0.1.0
```

## 9. Create the GitHub release

* [ ] Go to GitHub → Releases → "Draft a new release".
* [ ] Choose tag: `v0.1.0`.
* [ ] Release title: `Paper2Code-Agent v0.1.0`.
* [ ] Copy-paste the body of
      [`docs/release_notes_v0.1.0.md`](release_notes_v0.1.0.md)
      into the description box.
* [ ] Tick **"Set as the latest release"**.
* [ ] Click **"Publish release"**.

## 10. Optional: add screenshots and a screencast

* [ ] (Optional) Add 1–3 screenshots to
      `docs/case_studies/assets/` (Streamlit UI, the report's
      Reproduction Score section, the API `/docs` page).
* [ ] (Optional) Record a 3–5 minute screencast using the script
      in [`docs/demo_talk_track.md`](demo_talk_track.md) and link
      it from the release body.

## 11. Post-release sanity

* [ ] Visit the repo front page — the README renders.
* [ ] Visit the Releases page — the v0.1.0 release is on top.
* [ ] Run the audit locally one more time:

  ```bash
  python scripts/release_audit.py --skip-pytest
  ```

  Expected: `pass=13 fail=0 skip=1 total=14`.
* [ ] Run the full test suite once more:

  ```bash
  python -m pytest -q
  ```

  Expected: 327 passed.

If anything in steps 4, 6, 7, 11 fails, **do not publish**. Fix
the underlying issue, re-run the audit, and revisit the checklist.
