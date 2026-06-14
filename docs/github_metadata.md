# GitHub Repository Metadata (v0.1.0)

These are the **recommended** values for the GitHub repo front
page. None of this is committed to the repo — the operator pastes
it into the GitHub UI when creating the repository.

## Repo name

`paper2code-agent`

Lower-case, hyphen-separated, matches the project one-liner.

## Description (one-liner)

> AI paper reproduction assistant that turns PDF/arXiv papers
> into runnable PyTorch scaffolds and evaluates reproduction
> quality.

* 117 characters — fits the GitHub "About" box.
* Mentions the input (PDF / arXiv), the output (PyTorch
  scaffolds), and the differentiator (reproduction score).
* Avoids the words "any paper" / "all papers" / "state-of-the-art"
  — those are caught by the release-audit exaggeration check.

## Topics (12, comma-separated on GitHub)

```
ai, llm, paper-reproduction, pytorch, fastapi, streamlit, claude-code, arxiv, huggingface, research-tools, agentic-ai, machine-learning
```

Topics should be picked to maximise discoverability without
spamming GitHub's topic search. Order does not matter; the order
above is alphabetical.

## About / website (optional)

Leave blank for v0.1.0. Once a docs site is published, point the
website field at it.

## Default branch

`main`.

## License

MIT — see `LICENSE` at the repo root. GitHub auto-detects it
when `LICENSE` is on `main`.

## .gitignore / README

We bring our own `README.md` and `.gitignore`. Do **not** check
"Initialize this repository with a README" / "Add .gitignore" /
"Add a license" on the GitHub create-repo page.

## Social preview (optional, post-release)

* A 1280×640 image with the project one-liner and the Mermaid
  flowchart works well. Save it to
  `docs/case_studies/assets/social_preview.png` and upload it
  under Settings → Social preview.

## Pinned repositories (optional, post-release)

If the operator maintains a personal GitHub, pinning
`paper2code-agent` next to the resume-bullets / case-studies
repos gives a coherent profile.
