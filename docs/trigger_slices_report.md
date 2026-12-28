# Trigger slices 1-2 report

Date 2026-12-28. Offline only. No AWS call, no commit, no deploy. No REST/MCP route, agent tool,
IAM file, AWS client or state machine was added (`tests/fixtures/pre_agent_surface.json` untouched).

## Step A: design updated
`docs/pipeline_trigger_design.md` (277 lines) now carries review findings S1-S7, the 8 gaps,
owner decisions 1-12 and a fact table. `[unverified]` marks kept where the review could not
confirm a claim (execution name from a rule, conditional put, scoped `.sync` ListTags,
`StopExecution` on `.sync`, per-machine concurrency, lifecycle rule, bucket versioning).
`output_uri` was dropped: the job runs with `--artifact-base triggers/<id>/runs/<hash>`.

## Step B (slice 1): contract, paths, settings
- `ml_engine/contracts/pipeline.py`: `TriggerState`, `TriggerCaps`, `TriggerRecord` (`model_view()`
  leaves out `rule_arn` and `machine_arn`).
- `ml_engine/io/layout.py`: `TRIGGER_*` constants, `trigger_incoming_filter`,
  `trigger_matches_incoming`, `trigger_prefix_problems`, `TriggerLayout`. Rules: input under
  `triggers/<id>/incoming/`, output under `triggers/<id>/`, never inside or containing
  `incoming/`, not the marker folders.
- `backend/config.py`: `triggers_enabled` (false), two role ARNs, DLQ ARN, caps defaults,
  `_trigger_problems()` in `problems()`. Nothing enabled by default. The poll-interval setting from
  the design was not added (the existing poller setting is reused).
- `infra/server/ml-factory.env.example`: commented block.
- `scripts/inherited_manifest.py` descriptions for `layout.py` and `contracts/pipeline.py`;
  `tests/inherited_manifest.json` re-recorded (2 lines; no inherited hash changed).

## Step C (slice 2): shared job spec
`backend/orchestration/sagemaker.py`: `scoring_plan()` and `build_scoring_request()` (pure).
`start_scoring` builds its plan through `scoring_plan` via a new optional `planner` argument of
`_start_side_job`; other side jobs are unchanged. Golden file
`tests/fixtures/scoring_job_spec_golden.json` was captured from the code BEFORE the refactor and
the request is identical after it (default image and pinned image cases).

## Tests (one file at a time, all pass)
| File | Passed |
|---|---|
| tests/backend/test_trigger_slice1.py (new) | 39 |
| tests/backend/test_scoring_job_spec.py (new) | 6 |
| tests/test_inherited_manifest.py | 4 |
| tests/backend/test_config_and_pricing.py | 24 |
| tests/agent/test_settings.py | 5 |
| tests/infrastructure/test_iam_policies.py (untouched) | 21 |
| tests/backend/test_sagemaker_orchestrator.py | 59 |
| tests/backend/test_pipelines.py | 13 |
| tests/backend/test_consumers_single_split.py | 9 |

`ruff check .`: all checks passed. Files kept CRLF (the files that were LF stay LF).

## Not built
Trigger service, state machine generator, IAM files and the PassRole test change (needs owner
decision 9), agent tools, routes, watchdog, machine-side markers, raw-column list in the pipeline
record, USD cap.

## Not verified
Full suite not run (memory). Nothing tried on AWS. `TriggerLayout` paths and the filter are tested
as pure functions; whether a real rule accepts that filter is untested. Other uncommitted changes
in the tree (agent files, `pre_agent_surface.json`) were not touched.