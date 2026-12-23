# Design: Saved pipelines and S3-upload triggers

Status: DRAFT for owner review. No code written. Nothing here has run on real AWS.

## Goal

The user trains a model with the ML Assistant, saves it as a named **pipeline**, and then
connects an S3 folder to it. A file that lands in that folder is scored automatically on
SageMaker and the predictions are written back to S3.

```
S3 upload -> EventBridge rule -> Step Functions -> SageMaker scoring job -> predictions in S3
```

## What already exists (verified in code)

| Piece | Where | Note |
|---|---|---|
| Fitted preprocessing + model saved per experiment | `models/<name>/model.joblib`, preprocessor joblib (`ml_engine/io/layout.py`) | Outlier, NA, scale and encode steps are inside the saved pipeline. |
| Batch scoring job | `jobs/scoring/main.py` | Loads saved pipeline + model, applies approved derived features, never re-fits, target not needed. |
| Scoring contracts | `ml_engine/contracts/scoring.py` | `ScoringRequest`, `ScoringReport` (records `image_uri` and `training_image_uri`). |
| Scoring service + orchestrator | `backend/services/analysis.py`, `backend/orchestration/sagemaker.py` (`start_scoring`) | Already runs the job on the **training image** (`training_image(experiment_id)`), so a saved model is scored on the image that made it. |
| Step Functions policy | `infra/iam/step_functions_policy.json` | Marked "not used yet". Starting point only. |

So "preprocess then score" needs no new step. The saved pipeline does both.

## What is missing

1. No agent tool, MCP tool or REST route starts scoring. The service exists, nothing calls it.
2. No named, versioned, immutable "saved pipeline".
3. No EventBridge rule or Step Functions machine is created by anything.
4. No IAM policy allows the control plane to create them.

## Scope

In: saved pipelines, manual scoring tool, S3-upload triggers (create, list, pause, resume,
delete), IAM files, tests, agent prompt notes.

Out: real-time or serverless endpoints (platform rule: no endpoint), model monitoring and drift,
automatic retraining, SNS or email alerts (optional later), triggers on buckets outside the
artifact bucket (phase 2).

## Design decisions

### D1. A saved pipeline is a frozen record plus its own copy of the artifacts

`PipelineVersion` (`ml_engine/contracts/pipeline.py`, versioned): `name`, `version` (int, from 1),
`experiment_id`, `model_name`, `problem_type`, `target_column`, `feature_columns`, `config_hash`
(SHA-256 of the frozen experiment configuration), `primary_metric` and `primary_score`,
`training_image_uri`, `library`, `library_version`, `package_versions`, `snapshot_uri`,
`created_at`, `created_by`.

- Immutable. A change means a new version. Names are unique per owner (the owner key is part of
  the path) and match `^[a-z0-9][a-z0-9_-]{1,39}$`.
- **Copy, not reference (decided during build, replaces the earlier "pin" idea).** A retrain moves
  the experiment's `models/`, `preprocessing/`, `validation/` and `environment/` into `runs/` and
  clears them, and the scoring job reads them from the experiment. A reference would break at the
  next retrain. Saving copies, server side, the five files scoring needs into
  `ml-factory/pipelines/<owner_key>/<name>/v<N>/snapshot/`, laid out like an experiment
  (`config/experiment_config.json`, `validation/validation.json`, `models/<m>/model.joblib` and
  `metadata.json`, `preprocessing/preprocessor_<strategy>.joblib`, `environment/environment.json`).
  `PipelineLayout` in `ml_engine/io/layout.py` owns these paths.
- `pipeline.json` is written last, so a version exists only when its snapshot is complete. A failed
  save leaves orphan files but consumes no version number.
- No pin on the experiment is needed. Scoring runs are still recorded under the experiment that
  produced the pipeline (`ScoringRequest.model_base` points the job at the snapshot). If that
  experiment is deleted, scoring with the pipeline is refused with a clear error. Open item for
  the trigger phase, which should not depend on the experiment staying alive.
- Only a model with a completed training result can be saved. A model type the scoring job cannot
  load (`get_plugin` fails, e.g. an ensemble) is refused at save time.
### D2. Manual scoring first: `score_dataset`

An agent tool over the existing `AnalysisService.start_scoring`, extended with an optional
`pipeline` argument. With a pipeline the request carries `model_base` (the snapshot) and
`pipeline` (`name@vN`); the orchestrator is given `image_uri=pipeline.training_image_uri`, so the
model is scored on the image it was trained on, not the experiment's latest. The job reads the
model, preprocessing, configuration and environment from the snapshot and writes outputs under the
experiment, as today. Costly class: needs approval, estimator `processing`.

Surfaces: agent tools only (`save_pipeline`, `list_pipelines`, `get_pipeline`, `score_dataset`,
`get_scoring`). The MCP server already has `start_batch_scoring` and `get_batch_scoring` for a
plain experiment model. New MCP tools and REST routes are deferred: the pre-agent surface is
frozen by `tests/fixtures/pre_agent_surface.json`, so adding them is a deliberate baseline change
the owner should approve.
### D3. Trigger path: EventBridge -> Step Functions -> SageMaker, no Lambda

- One S3 prefix per trigger, inside the artifact bucket:
  `triggers/<trigger_id>/incoming/` (watched) and `triggers/<trigger_id>/predictions/` (output).
  Default is inside the artifact bucket so no new bucket permissions are needed.
- The bucket must have EventBridge notifications switched on. That is a one-time bucket setting.
  The server does **not** get `s3:PutBucketNotification` (least privilege). The create tool only
  checks the setting and, if it is off, says what an admin must switch on.
- EventBridge rule `mlf-<trigger_id>`: source `aws.s3`, detail-type `Object Created`, filtered on
  bucket, key prefix `incoming/` and an optional suffix (`.csv`, `.parquet`). Target is the
  trigger's Step Functions machine, through a small EventBridge role that may only call
  `states:StartExecution` on that machine.
- State machine `mlf-<trigger_id>` does: write `ScoringRequest` JSON to S3 (SDK integration with
  intrinsic functions) -> `sagemaker:createProcessingJob.sync` -> on error write the existing
  scoring failure marker.
- **No drift between manual and triggered runs:** the processing-job parameters (image, instance,
  arguments, environment, max runtime, role) come from one function in `backend/orchestration/`
  that both `start_scoring` and the state-machine generator call. The generator never hand-copies
  settings.
- Alternative considered: a Lambda in the middle (more code to ship and patch) and an API
  destination calling the MCP server (the server is internal, AWS cannot reach it). Rejected.
- Fallback if the owner's account blocks Step Functions or EventBridge rule creation: the existing
  status poller lists the `incoming/` prefix and starts scoring itself. Slower, needs no new AWS
  resources, but only works while the server is up.

### D4. Safety rules for triggers (cost and loops)

1. **No loops.** The output prefix must not be inside the input prefix, and the rule filter is
   anchored to the input prefix. Checked at creation and again in a test.
2. **No duplicates.** `scoring_id` and the execution name are a hash of
   (bucket, key, etag or version id). EventBridge delivers at least once, and Step Functions
   refuses a second execution with the same name and input, so a repeat event does nothing.
3. **Spend cap.** Each trigger has `max_files_per_day` (default 20) and `max_file_size_mb`
   (default 500). A watchdog in the existing poller counts executions (`states:ListExecutions`)
   and disables the rule (`events:DisableRule`) when the cap is hit. The count can overshoot a
   little, because the watchdog runs on an interval. This is stated in the approval text.
4. **Bounded runs.** State machine timeout and SageMaker `MaxRuntimeInSeconds` are set from
   the estimator, never unlimited.
5. **Schema guard.** The scoring job already fails with `FEATURE_COLUMNS_MISSING` when columns
   are missing. The failure marker is the user-visible signal.
6. **Approval always.** Creating, resuming or deleting a trigger always needs the user's approval,
   in every mode including Autopilot (same rule as free-form runs). The approval card shows
   pipeline name and version, watched folder, suffix, caps, and the estimated cost per file.
7. **Naming and tags.** Every AWS object is named `mlf-...` and tagged
   `ml-factory:trigger=<id>`. IAM allows actions only on `mlf-*` resources.

### D5. Trigger record is the source of truth; AWS objects are reconciled

`TriggerRecord` in S3: `trigger_id`, `name`, `pipeline` (name, version), `input_prefix`,
`output_prefix`, `suffix`, `caps`, `state` (`creating|active|paused|deleting|failed`), AWS ARNs,
`created_by`, `session_id`.

- Create order: state machine, then rule, then target. On any failure, undo in reverse and set
  `failed`. Delete is the reverse and idempotent.
- A `reconcile` check (run on server start and on `list_triggers`) reports a rule or machine that
  exists without a record, or a record whose AWS object is gone. It reports, it does not delete.
- The agent can touch only triggers linked to its session and owned by the user (existing rule).

### D6. Agent tools

| Tool | Class | Does |
|---|---|---|
| `save_pipeline` | mutating | Freeze a trained model as `PipelineVersion` |
| `list_pipelines`, `get_pipeline` | read | Show saved versions and metrics |
| `score_dataset` | costly | Run scoring once on a session dataset |
| `create_trigger` | costly, approval always | Create machine, rule, target |
| `list_triggers`, `get_trigger_runs` | read | Show triggers and recent executions |
| `pause_trigger`, `resume_trigger` | costly, approval | Disable or enable the rule |
| `delete_trigger` | costly, approval | Remove rule, machine, record (predictions stay) |

The model never sees S3 URIs. Tool results show folder aliases (`incoming`, `predictions`);
the user gets the real upload location from the CLI or web panel. Existing result redaction
already rewrites S3 URIs.

### D7. IAM

New file `infra/iam/trigger_policy.json`, attached to the control-plane role:
- `events:PutRule, PutTargets, RemoveTargets, DeleteRule, EnableRule, DisableRule, DescribeRule,
  TagResource` on `rule/mlf-*`.
- `states:CreateStateMachine, UpdateStateMachine, DeleteStateMachine, DescribeStateMachine,
  ListExecutions, TagResource` on `stateMachine:mlf-*`.
- `iam:PassRole` for only the two new roles below.
- `s3:GetBucketNotificationConfiguration` on the artifact bucket (read only).

Two new roles with trust and policy files:
- `mlf-trigger-events`: may call `states:StartExecution` on `mlf-*` machines.
- `mlf-trigger-machine`: may `sagemaker:CreateProcessingJob/Describe/Stop`, write the request and
  failure marker under `triggers/*` and the experiment prefixes, and `iam:PassRole` on the
  existing SageMaker job role. Starts from `step_functions_policy.json`.

The existing policy-test rule (only a short list of statements may use `Resource: "*"`) must
still pass. Settings `ML_FACTORY_TRIGGER_EVENTS_ROLE_ARN` and `ML_FACTORY_TRIGGER_MACHINE_ROLE_ARN`
are added in `backend/config.py` only (platform rule).

### D8. Contract and file-change rules

- New contracts are additive and versioned. `ScoringRequest` may gain an optional
  `output_uri` so triggered runs write under the trigger prefix; default `None` keeps today's
  path. Check whether `jobs/scoring/` and `ml_engine/contracts/scoring.py` are in
  `tests/inherited_manifest.json`; if so, the change must be additive and the manifest updated by
  the reviewed `scripts/inherited_manifest.py --write` step.
- All paths go through `ml_engine/io/layout.py`. Only `backend/config.py` reads environment.
  `boto3` is imported lazily in `backend/`. `ml_engine/` imports nothing from `backend/`.

## Testing

Offline by default, no AWS account, sockets blocked in `tests/agent/`.
- Unit and property tests: loop guard rejects overlapping prefixes; `scoring_id` is deterministic
  and a repeat event maps to the same id; create then delete leaves nothing behind, including when
  each step fails in turn; a saved pipeline version never changes; approval is required in every
  mode; generated state machine JSON matches a golden file and uses the same job parameters as
  `start_scoring`.
- Service tests with botocore Stubber or moto for `events`, `stepfunctions` and `s3`.
- IAM tests: new policies are valid JSON, scoped to `mlf-*`, no new wildcard resources.
- Opt-in real-AWS smoke (`ML_FACTORY_AWS_TESTS=1`): create a trigger on a throwaway prefix, upload
  one small file, expect one execution and one predictions file, upload it again, expect no second
  run, delete everything.

## Phases

1. `PipelineVersion` contract, layout paths, `save_pipeline`, `list_pipelines`, pin on experiment.
2. `score_dataset` through service, REST, MCP and agent tool. Smoke test on real AWS.
3. Shared job-parameter function; state machine generator; golden tests.
4. `TriggerRecord`, trigger service (create, pause, resume, delete, reconcile), IAM files, config.
5. Agent tools, approval views, estimator entry, prompt notes, CLI and web panel list view.
6. Watchdog for caps in the poller; real-AWS smoke test; docs in `infra/server/README.md`.

## Open questions for the owner

1. Is EventBridge for S3 allowed, and can an admin switch it on for the artifact bucket? Can the
   server role create rules and state machines named `mlf-*`? If not, use the poller fallback.
2. Reference experiment artifacts (pin) or copy them into the pipeline prefix?
3. Should triggers also watch buckets other than the artifact bucket (needs admin setup and more
   IAM)? This spec says no for now.
4. Defaults for caps: 20 files per day and 500 MB per file. Change them?
5. Notify on failure (SNS or email)? Left out of v1.
