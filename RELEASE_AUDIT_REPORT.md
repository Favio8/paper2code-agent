# Release Audit Report

_Generated at 2026-06-14T13:39:19+00:00 (UTC) by `scripts/release_audit.py`._

**Overall status: `pass`**

Summary: 14 pass, 0 fail, 0 skip (14 total).

| # | Check | Status | Evidence |
| --- | --- | --- | --- |
| 1 | `required_files` | **pass** | all 14 required files present |
| 2 | `readme_quality` | **pass** | README.md is 14879 chars and contains all required sections |
| 3 | `doc_link_check` | **pass** | scanned 32 markdown files; no broken relative links |
| 4 | `secret_scan` | **pass** | no well-known secret shapes found in repository text (tests/ excluded) |
| 5 | `gitignore` | **pass** | .gitignore contains all 7 required patterns |
| 6 | `python_imports` | **pass** | all 13 app modules import cleanly |
| 7 | `api_routes` | **pass** | all 13 required routes are registered |
| 8 | `scripts_help` | **pass** | all 3 scripts accept --help and exit 0 |
| 9 | `offline_demo_smoke` | **pass** | run_demo_case.py --help exits 0 and the source is well-formed |
| 10 | `docker_static` | **pass** | Dockerfile 1370 chars; docker-compose has backend+frontend |
| 11 | `ci_config` | **pass** | CI workflow is 1063 chars and uses mock extractor |
| 12 | `pytest` | **pass** | exit=0; last 3 lines: -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html \| 378 passed, 1 warning in 141.47s (0:02:21) |
| 13 | `exaggeration_claims` | **pass** | no exaggeration patterns detected in release-facing docs |
| 14 | `large_files` | **pass** | no files exceed 200 KiB (outside skipped dirs) |

All 14 checks passed. This release is ready to tag.
