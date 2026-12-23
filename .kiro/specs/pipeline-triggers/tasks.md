# Implementation Plan: Saved pipelines and S3-upload triggers

## Overview

Python, following `design.md` and `requirements.md`. Build bottom-up: contracts and layout, saved
pipelines, manual scoring, then triggers, IAM, agent tools, watchdog, smoke test. Phases 1 and 2
are useful alone. Commands: `.venv\Scripts\python -m pytest -q`,
`.venv\Scripts\python -m ruff check .`, `.venv\Scripts\python -m ruff format --check .`.

Every change to a file listed in `tests/inherited_manifest.json` is additive, then
`.venv\Scripts\python scripts/inherited_manifest.py --write` after review.

## Task Dependency Graph

```
1 contracts + layout
└─▶ 2 pipeline service (save, list, get, pin)
     └─▶ 3 scoring service/API/MCP/agent tool
          └─▶ 4 checkpoint
               └─▶ 5 shared job-parameter function
                    └─▶ 6 state machine generator (golden tests)
                         └─▶ 7 trigger service + IAM + config
                              └─▶ 8 agent tools + approval views
                                   └─▶ 9 watchdog + reconcile
                                        └─▶ 10 smoke test + docs + final checkpoint
```

## Tasks

- [x] 1. Contracts and layout
  - [x] 1.1 `ml_engine/contracts/pipeline.py`: `PipelineVersion` (done). `TriggerRecord`, `TriggerCaps`,
    `TriggerState` come with task 7.
  - [x] 1.2 `ml_engine/io/layout.py`: `PipelineLayout` (record + experiment-shaped snapshot).
    Additive; manifest description updated. Trigger paths come with task 7.
  - [x] 1.3 `ScoringRequest.model_base` and `.pipeline`, `ScoringReport.pipeline` (all default
    `None`, existing path unchanged). `output_uri` is left to task 7, where triggers need it.
  - [x] 1.4 Contract round-trip test (`tests/backend/test_pipelines.py`).

- [x] 2. Pipeline service
  - [x] 2.1 `backend/services/pipelines.py`: save (trained, completed model, next version, snapshot
    copy, record written last), list, get, owner-scoped by path.
  - [x] 2.2 Replaced by a copy (see design D1): a retrain clears the experiment's own copies, so a
    pin would not have kept the pipeline alive.
  - [x] 2.3 Tests: immutability, versioning, ownership, refusal paths, failed save, retrain survival.

- [x] 3. Manual scoring
  - [x] 3.1 `AnalysisService.start_scoring(pipeline=...)` and `PipelineService.start_scoring`; the
    job reads the snapshot; the orchestrator pins the training image (`start_scoring(image_uri=)`).
  - [x] 3.2 Agent tools `save_pipeline`, `list_pipelines`, `get_pipeline`, `score_dataset`,
    `get_scoring` in `backend/agent/tools_pipelines.py`. REST and MCP tools are deferred: the
    pre-agent surface is frozen by `tests/fixtures/pre_agent_surface.json` and needs the owner's
    approval to change.
  - [x] 3.3 Tests with the `InlineOrchestrator`; no storage URI reaches the tool result.

- [ ] 4. Checkpoint
  - [x] 4.1 Full offline suite and `ruff check .` green; new files formatted; manifest updated.
  - [ ] 4.2 Real-AWS smoke of `score_dataset` (small cost). Not run: it needs AWS access and a
    trained experiment on real SageMaker.

- [ ] 5. Shared job-parameter function
  - [ ] 5.1 One function in `backend/orchestration/` returns the processing-job spec (image,
    instance, args, env, max runtime, role). `start_scoring` calls it.
  - [ ] 5.2 Test: spec identical before and after the refactor.

- [ ] 6. State machine generator
  - [ ] 6.1 Pure function: spec + trigger record -> state machine JSON (write request, createProcessingJob.sync,
    catch -> failure marker, timeout).
  - [ ] 6.2 Golden file test; test that it uses the task 5 spec.

- [ ] 7. Trigger service, IAM, config
  - [ ] 7.1 `backend/services/triggers.py`: folder overlap check, bucket EventBridge check, create
    with rollback, pause, resume, delete (idempotent), list, runs.
  - [ ] 7.2 `infra/iam/trigger_policy.json`, `trigger_events_trust.json`, `trigger_events_policy.json`,
    `trigger_machine_trust.json`, `trigger_machine_policy.json`; update `infra/iam/README.md`.
  - [ ] 7.3 Settings for the two role ARNs in `backend/config.py` only.
  - [ ] 7.4 Tests: Stubber/moto for events, stepfunctions, s3; failure injected at each create step;
    IAM scope test.

- [ ] 8. Agent surface
  - [ ] 8.1 Tools `create_trigger`, `list_triggers`, `get_trigger_runs`, `pause_trigger`,
    `resume_trigger`, `delete_trigger`. Approval always, in every mode.
  - [ ] 8.2 Approval view with folders, suffix, caps, cost per file, overshoot note.
  - [ ] 8.3 Prompt notes in `backend/agent/prompts.py`; audit entries.
  - [ ] 8.4 Tests: approval in Autopilot, session ownership, no URIs in tool results.

- [ ] 9. Watchdog and reconcile
  - [ ] 9.1 Poller job: count executions per trigger, disable the rule at the cap.
  - [ ] 9.2 Reconcile report on start and list. Report only.
  - [ ] 9.3 Tests: cap reached, overshoot, orphan objects reported not deleted.

- [ ] 10. Smoke test, docs, final checkpoint
  - [ ] 10.1 Extend `scripts/agent_smoke.py` or add `scripts/trigger_smoke.py`: create, upload one
    file, expect one run, upload again, expect none, delete all.
  - [ ] 10.2 Document admin steps (EventBridge on the bucket, new roles) in `infra/server/README.md`.
  - [ ] 10.3 Full suite, ruff, manifest check.
