# Security Policy

Paper2Code-Agent touches real subprocesses, real network calls
(opinionated allow-lists), and real files. This document calls
out how to report a vulnerability, what the project does to
limit blast radius, and what the operator is still responsible
for.

## Supported versions

| Version | Supported |
| --- | --- |
| `0.1.x` | yes (current MVP) |
| `< 0.1.0` | no |

## Reporting a vulnerability

Please **do not** open a public GitHub issue for a security
problem. Use GitHub's private vulnerability reporting
(Repository → Security → Advisories → "New draft security
advisory"). If that is unavailable, email
`security@example.invalid` (placeholder — replace before the
first public release).

A good report includes:

* A minimal reproduction (a small script, a curl command, or
  a path through the UI).
* The expected behaviour vs. the actual behaviour.
* The version (`git rev-parse HEAD`) and the operating system.
* Whether you want public credit.

We aim to acknowledge within 72 hours and to ship a fix or a
workaround in the next release cycle. Critical issues may be
shipped out of cycle.

## Secret handling

* **Never** commit `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `MINIMAX_API_KEY`, `MINIMAX_AUTH_TOKEN`, or any similar
  token. `.gitignore` already excludes `.env` and `.env.*`.
* The Claude Code runner strips these env vars from the
  spawned process as a defense in depth.
* `scripts/release_audit.py` performs a repository-wide
  secret scan before tagging a release. Any `fail` is a
  blocker.
* If a key is ever leaked, **treat it as compromised**:
  rotate it immediately and remove it from the git history
  (e.g. `git filter-repo`).

## Claude Code Runner risks

`POST /claude-code/prepare` and `POST /claude-code/run` with
`auto_run=false` are safe — they only write a prompt file.

`POST /claude-code/run` with `auto_run=true` spawns the local
`claude` CLI. The agent:

* has shell access to the project directory,
* is allowed to edit files inside the project directory,
* is forbidden by the prompt's hard rules from
  `git push`, deletion of user files, starting long-running
  services, downloading real datasets, and writing
  secrets.

The hard rules are **guidelines the agent is told to
follow**, not kernel-level restrictions. Do not expose
`auto_run=true` to a network you do not control.

> If you deploy the FastAPI app to a public server: require
> authentication, set `auto_run=false` permanently, or remove
> `/claude-code/run` from the public surface.

## Generated code risks

* `generated_projects/` is git-ignored except for `.gitkeep`.
* The generated project is a *skeleton* — review it before
  running on real data, especially `src/train.py` and
  `src/evaluate.py`.
* The smoke test (`pytest tests/test_smoke.py`) depends only
  on the toy dataset. The reproduction score is a heuristic
  and does not certify correctness.

## arXiv downloader boundary

* Only `arxiv.org` and `export.arxiv.org` are accepted.
  Other domains are rejected at the `normalize_arxiv_id`
  step.
* Path traversal (`../`, `..\`, leading `/`) is rejected.
* Downloads cap at 20 MiB; the stream is checked in real
  time, not just by `Content-Length`.
* PDFs are validated by magic bytes (`b"%PDF"` in the first
  4 KB).
* The cache is written atomically (`.part` + `os.replace`)
  so a partial download never replaces a good one.
* The fetcher does not follow HTML redirects to other
  domains.

## HuggingFace download boundary

* The generated project's default is `dataset.source: "toy"`.
* `use_huggingface` defaults to `false`.
* `src/dataset_registry.py` only lists recognised
  `DatasetSpec`s; it does not download anything itself.
* Switching to real data is a deliberate, manual operator
  action: edit `configs/default.yaml`, install `datasets`,
  then run.

## Public-server warning

The FastAPI app is **not** designed to be exposed on a public
network out of the box. If you must:

1. Put it behind a reverse proxy that adds authentication
   and rate limiting.
2. Disable `auto_run=true` permanently (the Claude Code
   runner should never be invoked from a public request).
3. Disable the arXiv download endpoint, or restrict it to
   authenticated users, to prevent abuse as an open proxy.
4. Mount `generated_projects/` and `.cache/` on a volume
   with appropriate filesystem permissions.
5. Never pass through API keys via headers, query strings,
   or environment variables that the FastAPI app may echo
   in its logs.

## Out of scope

* Bugs in the **mock** extractor are not security issues
  unless they cause unexpected file writes, network calls,
  or subprocess spawns.
* Performance issues in the offline evaluator are not
  security issues.
* The fact that the MVP does not fully reproduce arbitrary
  papers is a **known limitation**, not a vulnerability.
  See `CHANGELOG.md` and `docs/safety.md`.
