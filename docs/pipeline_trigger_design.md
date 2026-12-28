# Design: S3 + EventBridge trigger for saved pipelines

Status: DESIGN (2026-12-28, revised after `docs/pipeline_trigger_design_review.md`). Slices 1-2 are
built offline (see `docs/trigger_slices_report.md`). Nothing exists in AWS.
Builds on `.kiro/specs/pipeline-triggers/`. "[unverified]" marks a claim not confirmed in this
repo's code or in AWS in this account. "[confirmed]" means confirmed against AWS docs by the review.

## 1. State: built vs only designed

| Piece | Status | Where |
|---|---|---|
| `PipelineVersion` contract | built | `ml_engine/contracts/pipeline.py` |
| `PipelineLayout` (record + snapshot copy) | built | `ml_engine/io/layout.py` |
| `PipelineService.save/list/get/start_scoring` | built | `backend/services/pipelines.py` |
| Scoring through a pipeline (`model_base`) | built | `backend/services/analysis.py:259-322`, `ml_engine/contracts/scoring.py` |
| Scoring processing job, no endpoint | built | `backend/orchestration/sagemaker.py` (`start_scoring`) |
| Job tags `ml-factory:experiment/execution/stage/model` | built | `sagemaker.py` |
| Agent tools `save_pipeline`, `score_dataset`, ... | built offline | `backend/agent/tools_pipelines.py` |
| `TriggerRecord`, trigger paths, trigger settings | built (slice 1), offline | contracts, layout, config |
| Shared scoring job-spec function | built (slice 2), offline | `backend/orchestration/sagemaker.py` (`scoring_plan`, `build_scoring_request`) |
| State machine generator, trigger service, IAM files, tools, watchdog | NOT built | spec tasks 5-10 |
| Real-AWS smoke of `score_dataset` | NOT run | spec task 4.2 |
| Sweeper for orphan jobs | NOT built | `docs/sagemaker_unattended_audit.md` item 3 |

## 2. Event path

```
 uploader --PutObject / CompleteMultipartUpload--> S3 bucket (EventBridge ON, admin)
                                  | "Object Created" (also after multipart completes) [confirmed]
                                  v
                   EventBridge rule mlf-<trigger_id>
                   filter: detail-type, bucket, key prefix triggers/<id>/incoming/, suffix
                                  | RetryPolicy + DeadLetterConfig (SQS)
                                  v
                   Step Functions (Standard) mlf-<trigger_id>
                     1 claim: seen/<hash> marker
                     2 headObject: size cap, then copyObject incoming -> runs/<hash>/input
                       with CopySourceIfMatch = event etag
                     3 write ScoringRequest JSON under runs/<hash>/
                     4 sagemaker:createProcessingJob.sync (--artifact-base runs/<hash>)
                     5 Catch: write failed marker, emit EventBridge event
                                  v
                   predictions at triggers/<id>/runs/<hash>/scoring/<scoring_id>/
```

Target pick: Step Functions direct. No inbound path to the server, no Lambda, runs with the server
off. Lambda only if a cheap header check is wanted later. SQS + server poller is the fallback if
the account blocks rules or machines. API destination is rejected (needs inbound access).

EventBridge on the bucket sends events for ALL prefixes to the default bus. The rule must filter on
detail-type, bucket, prefix and suffix, and no other broad rule may exist on that bus.

DLQ and retry on a rule target: [confirmed] (standard SQS, same region, `MaximumRetryAttempts`,
`MaximumEventAgeInSeconds`). With `PutTargets` the queue policy is NOT added. An admin attaches
`sqs:SendMessage` for `events.amazonaws.com` with `aws:SourceArn` = `rule/mlf-*`. Permission errors
go to the DLQ without retry.

## 3. Idempotency (corrected S3, S4)

S3 events are at-least-once and unordered.

1. Key = `bucket|key|etag|versionId`. `versionId` is empty unless bucket versioning is on [check
   the bucket, not readable offline]. `hash = States.Hash(that string, MD5)` (32 hex; Step Functions cannot cut a SHA-256). One id is used for
   `runs/<hash>/` and `scoring_id`. (The earlier text hashed only the key; that would block a real
   overwrite for 90 days and is dropped.)
2. Execution name = hash is UNVERIFIED. A rule target may not accept a chosen name; the docs I could
   fetch conflict. Do not build on it before a `PutTargets` smoke test in this account.
   `StartExecution` is idempotent only for the same name AND same input while running; a closed
   execution is refused for 90 days [confirmed].
3. Safe default that does not need the name: state 1 claims `seen/<hash>.json`. Preferred: S3
   conditional put (`IfNoneMatch: *`) [unverified through the Step Functions SDK integration].
   Fallback: `headObject` on `seen/<hash>`, put if absent. This has a race window for events within
   milliseconds. Accept at most one duplicate; the daily file cap bounds it.
   Fix round (docs/trigger_fixes_report.md): the claim fails closed (only 404 on the head, or 412 on
   the conditional put, is an answer; any other S3 error fails the run). The duplicate that passes
   the race ends as `AlreadySeen` when SageMaker answers "job name in use". A failure after the
   claim and before the job deletes `seen/<hash>`, so the same file can be uploaded again; a file
   whose job ran and failed needs a new name or new content (the job name is used up).
   The rule target sends `InputPath: $.detail` (no input template: its values are not escaped), and
   the machine's first state refuses any bucket or key that is not this trigger's `incoming/`.
4. Multipart etag is not the content MD5 and differs per upload of identical bytes. A "re-upload the
   same file" smoke test through a browser WILL score again. Use a single-part file for that test,
   or compare a content hash computed by the job.
5. An overwrite with new content is a new file and scores again. A writer that overwrites
   `latest.csv` every hour makes one job per overwrite; consider a minimum interval per trigger.

## 4. Safety

1. **Owned prefixes.** `input_prefix` and `output_prefix` both sit under `triggers/<trigger_id>/`.
   Output is never inside `incoming/`. Built and tested in slice 1 (`TriggerLayout`).
2. **No loop.** Rule filter anchored to `triggers/<id>/incoming/`; output is a sibling. Property test
   in slice 1 checks no output path can match the incoming filter.
3. **File copy before scoring (S5).** The job would otherwise read `incoming/` minutes after the
   event, and the file may change. Copy to `runs/<hash>/input` with `CopySourceIfMatch`; an overwrite
   fails the copy (fail closed). Copy limit 5 GB, cap 500 MB. Manual `start_scoring` pins the
   dataset the same way (`analysis.py:277`).
4. **Create-time resolution (S5).** `start_scoring` runs `validate_dataset` and sets
   `file_format` and `passthrough_columns` from the business context. The machine skips that. So
   `create_trigger` resolves `file_format` (from the suffix; other suffixes are rejected by the rule)
   and `passthrough_columns` once and stores both in the record.
5. **Schema check (S6).** The job already rejects missing columns: `jobs/scoring/main.py:61-67`,
   `FEATURE_COLUMNS_MISSING`, `failure.json` under its artifact base [confirmed]. It is not cheap
   (instance start, image pull, whole file loaded; the model is not yet loaded). Trap: `_derive` adds
   derived columns BEFORE the check, so `PipelineVersion.feature_columns` holds derived names that are
   not in the raw file. A header check against `feature_columns` would reject good files. Any
   future header check uses a RAW column list stored at save time (additive), not `feature_columns`.
   The job does not check dtypes, extra columns or all-NA files; do not call it a full schema check.
   Machine-side rejections (size, suffix) write a marker; job-side failures already write `failure.json`.
6. **Size limit.** `max_file_mb` default 500, checked with `headObject` `ContentLength`.
7. **Caps.** `max_concurrent` (2) and `files_per_day` (20). The watchdog counts executions and
   disables the rule at the cap; it can overshoot by one poll interval (say so on the card).
   Step Functions has no per-machine concurrency cap [unverified, plausible].
8. **Cost.** No USD cap until live prices exist (project rule: no hardcoded prices). The file count is
   the only hard cap now.
9. **Bounded runs.** `MaxRuntimeInSeconds` from `processing_max_runtime_seconds` plus a machine
   `TimeoutSeconds` slightly higher. The sweeper is not built, so this is the only bound.
10. **Approval** always for create, resume, update-version, delete (section 9).
11. **Lifecycle.** The artifact bucket has a lifecycle rule (2026-12-25). Not read. If it expires
    `incoming/` or `runs/` early, a late job misses its input. Check its prefixes against `triggers/`.

## 5. Auth and IAM (corrected S1)

- Principal of a triggered run = the trigger's `created_by`; `requested_by` = `trigger:<id>`. A trigger
  can only point to a pipeline of its own owner. No secrets: IAM roles only.
- Placeholders `${REGION}`, `${ACCOUNT_ID}`.

```
control plane role (server): add
  events:PutRule|PutTargets|RemoveTargets|DeleteRule|EnableRule|DisableRule|DescribeRule|TagResource
      on rule/mlf-*
  states:CreateStateMachine|UpdateStateMachine|DeleteStateMachine|DescribeStateMachine|
         ListExecutions|StopExecution|TagResource   on stateMachine:mlf-*
  states:ListStateMachines on *   (create checks the name is free; delete and reconcile look a
      machine up by name), events:ListRules|ListTargetsByRule on rule/* (reconcile)
  iam:PassRole on [mlf-trigger-events -> events.amazonaws.com,
                   mlf-trigger-machine -> states.amazonaws.com]
  s3:GetBucketNotificationConfiguration (read only). NO s3:PutBucketNotification.

mlf-trigger-events (trust events): states:StartExecution on stateMachine:mlf-*
mlf-trigger-machine (trust states):
  s3:GetObject|HeadObject  on triggers/*/incoming/*  and the pipeline snapshots
  s3:GetObject             on triggers/*/seen/*   (the claim's headObject; added by the fix round)
  s3:DeleteObject          on triggers/*/seen/*   (gives the claim back after a failure before the job)
  s3:ListBucket            on the artifact bucket, prefix triggers/*  (without it a missing object
      answers 403, not 404, and the claim fails closed: every file would fail)
  s3:GetObjectTagging|PutObjectTagging on the same keys if incoming files carry tags (copyObject)
  events:PutEvents         on event-bus/default   (the ScoringFailed event; its Catch hides a denial)
  s3:PutObject             on triggers/*
  sagemaker:CreateProcessingJob|DescribeProcessingJob|StopProcessingJob
      on processing-job/mlf-trigger-*          (name scope, NOT a request-tag condition)
  sagemaker:ListTags|AddTags  (the .sync example lists them on "*"; try processing-job/mlf-*,
      [unverified] that .sync accepts the scoped form)
  iam:PassRole on the existing SageMaker job role (to sagemaker)
  events:PutRule|PutTargets|DescribeRule on rule/StepFunctionsGetEventsForSageMaker*  (.sync)
  KMS: if ML_FACTORY_S3_KMS_KEY_ID is set, the statements of infra/iam/sagemaker_job_kms_policy.json,
      and the PutObject/copyObject states must send the SSE parameters.
```

Existing tests in `tests/infrastructure/test_iam_policies.py` stay untouched in slices 1-2.
- `test_passrole_is_scoped_to_sagemaker_only` fails for the two trigger roles (they pass to events and
  states). It needs a per-statement role -> service map. That is a test change and needs the OWNER's
  approval (decision 9). Do not hide the statements in a file not named `*_policy.json`.
- `ListTags` on `*` fails `test_no_resource_is_a_bare_wildcard` unless scoped or added to
  `NO_RESOURCE_LEVEL_ACTIONS` (a second test change, same approval).
- One shared machine role means trigger A's machine could touch trigger B's prefix. Accepted for v1.

## 6. Jobs, runs, failure (corrected S2, S7)

- The job does NOT need the source experiment. `jobs/scoring/main.py:49-51` reads model, config and
  preparation from `request.model_base` (the pipeline snapshot). It writes everything through
  `ExperimentLayout(base=--artifact-base)`. A trigger runs the job unchanged with
  `--artifact-base s3://.../triggers/<id>/runs/<hash>` and a pseudo `--experiment-id trigger-<id>`.
  NO `ScoringRequest.output_uri`, no job change, no manifest change for this.
- Triggered runs have NO `ExecutionRecord`. The machine calls SageMaker directly, so the status
  poller, the cost ledger and `enforce_budget` do not see them. Status comes from Step Functions plus
  the job's own `scoring.json` / `failure.json`. This is stated on the approval card.
- Tags: the existing `ml-factory:*` set plus `ml-factory:trigger=<id>` and
  `ml-factory:pipeline=<name>@v<N>`. Job name `mlf-trigger-<hash>`: the manual `job_name(...)` form (`mlf-trigger-<id>-<token>-scoring`)
  would be hashed down at run time, which a state machine cannot do, so the generator sets the name
  itself. The run hash is `States.Hash(bucket|key|etag|versionId, MD5)` (32 hex chars, fits the 63
  char limit; a dedupe key, not a security boundary). A retry resends the same name, which is safe.
  The IAM scope `processing-job/mlf-trigger-*` matches.
- Retry only on SageMaker throttling and capacity (max 2, backoff 2.0). Never on algorithm errors.
- Failure: `Catch` writes `failed/<hash>.json` and emits an EventBridge event `source=mlf.trigger,
  detail-type=ScoringFailed`. No SNS in v1.
- Auto-pause after N consecutive failures (default 3): watchdog disables the rule,
  `state=paused_failures`.
- Whether `StopExecution` stops a `.sync` SageMaker job: [unverified]. Smoke test it. If not, the
  pause and delete path calls `stop_processing_job`.
- `UpdateStateMachine`: running executions keep the old definition [confirmed]. Executions started
  within seconds after the update may still use the old one [confirmed caveat].
- Delete order: disable rule, drain or stop executions, remove target, delete machine, delete rule.
  `runs/` is kept on delete.

## 7. Versioning

A trigger pins `pipeline_name + pipeline_version` (immutable). `update_trigger_version` needs approval;
the record keeps `previous_version` for one-step rollback. No blue/green. Drift monitoring is later.

## 8. Settings, data model, surface

Settings (only `backend/config.py`, `ML_FACTORY_` prefix). Built in slice 1, nothing enabled by default:
`TRIGGERS_ENABLED` (false), `TRIGGER_EVENTS_ROLE_ARN`, `TRIGGER_MACHINE_ROLE_ARN`, `TRIGGER_DLQ_ARN`,
`TRIGGER_MAX_PER_OWNER` (5), `TRIGGER_DEFAULT_FILES_PER_DAY` (20), `TRIGGER_DEFAULT_MAX_FILE_MB` (500),
`TRIGGER_DEFAULT_MAX_CONCURRENT` (2), `TRIGGER_FAIL_PAUSE_AFTER` (3). The review notes the cap defaults
could live in the record only (fewer knobs); kept as settings for now. The poll interval reuses the
existing poller setting.

`TriggerRecord` (`ml_engine/contracts/pipeline.py`, path in `ml_engine/io/layout.py`):

```
schema_version, trigger_id, name
pipeline_name, pipeline_version, previous_version | None
input_prefix, output_prefix, suffix | None       # relative to artifact_root
file_format, passthrough_columns                 # resolved at create (S5)
caps: files_per_day, max_file_mb, max_concurrent
state: creating | active | paused | paused_failures | deleting | failed
rule_arn, machine_arn                            # never shown to a model
consecutive_failures, last_run_at
created_by, session_id, created_at, updated_at
```

Surface: the REST/MCP surface is frozen by `tests/fixtures/pre_agent_surface.json`. No trigger route
or tool is added yet. Later tools: `create_trigger`, `resume_trigger`, `update_trigger_version`,
`delete_trigger` (costly, approval in every mode), `pause_trigger` (no approval), `list_triggers`,
`get_trigger_runs` (read).

## 9. Approval rule

Create, resume, update-version, delete need the owner's approval in every mode, Autopilot included.
The card shows pipeline@version, folder aliases, suffix, caps, instance type, estimated cost per file
(live price or "unpriced"), the overshoot note, and that triggered runs are outside the budget guard.
Pause needs no approval (it only stops spend).

## 10. Slices

1. Contracts, layout, settings. DONE offline.
2. Shared job-spec function used by `start_scoring`, golden test. DONE offline. (`output_uri` dropped.)
3. Trigger service on fakes (events, stepfunctions, s3); failure injected at each create step; undo in reverse.
4. IAM files (after decision 9), agent tools, approval view, surface baseline change (owner approves).
5. Watchdog: count executions, caps, auto-pause, DLQ depth, reconcile report.
6. Machine-side markers; optional raw-column list in the pipeline record.
7. Later: USD cap from live prices, drift, SNS, sweeper.

Needs real AWS: EventBridge on the bucket; rule and machine create; `.sync` permissions; DLQ and retry;
target `Name` support; conditional put; duplicate events; `UpdateStateMachine` in flight; `StopExecution`
on `.sync`. One opt-in smoke (`ML_FACTORY_AWS_TESTS=1`): create, upload one single-part file, expect one
run and one output, delete all. Task 4.2 must pass first.

## 11. Gaps added by the review

1. Default bus carries every artifact write (section 2).
2. `runs/` holds predictions and failures of one file; delete keeps it.
3. In-place overwrite pattern: one job per overwrite; consider a minimum interval.
4. Triggered jobs are invisible to the budget guard until a USD cap exists.
5. Lifecycle rule vs `triggers/` prefixes unchecked.
6. Delete order matters (section 6).
7. No sweeper: only `MaxRuntimeInSeconds` and machine `TimeoutSeconds` bound a stray job.
8. Nine settings is many; ARNs are needed, cap defaults could be record-only.

## 12. OWNER DECISIONS

| # | Decision | Recommendation |
|---|---|---|
| 1 | Target | Step Functions direct, with smoke tests for execution naming and stop on `StopExecution` |
| 2 | Trigger records | S3 |
| 3 | Daily cost cap | File-count cap now; say on the card that triggered runs are outside the budget guard |
| 4 | Auto-pause after N | Yes, 3 |
| 5 | Schema check | Job-side now; a header check only against a RAW column list |
| 6 | Pause without approval | Yes |
| 7 | Other buckets | No for v1 |
| 8 | SNS | Later |
| 9 | Change the PassRole test and the wildcard test for the two trigger roles | Needs owner approval (S1) |
| 10 | Copy incoming file to `runs/<hash>/input` with `CopySourceIfMatch` | Yes |
| 11 | Run the job with `--artifact-base` under the trigger; no `output_uri` | Yes |
| 12 | Admin attaches the DLQ queue policy for `rule/mlf-*` | Add to the admin ask list |

## 13. Fact table

| Claim | Status |
|---|---|
| Object Created fires after multipart completes | confirmed |
| Execution name reuse after 90 days; closed = refused; same name+input idempotent while running | confirmed |
| Rule target can set the execution name | unverified, sources conflict |
| S3 conditional put via the Step Functions SDK integration | unverified |
| Target DLQ + retry; queue policy not added by `PutTargets` | confirmed |
| `.sync` needs `ListTags`/`AddTags`, PassRole, managed-rule events permissions | confirmed (example lists `*`); scoped form unverified |
| Tag condition on `CreateProcessingJob` | not needed; unverified |
| `UpdateStateMachine` keeps in-flight definitions | confirmed |
| No per-machine concurrency cap | plausible, unverified |
| Job rejects missing feature columns (`FEATURE_COLUMNS_MISSING`) | confirmed in code |
| `StopExecution` stops a `.sync` job | unverified |
| Lifecycle rule vs `triggers/`; bucket versioning | not checked |

Not checked: `tools_pipelines.py` body, `PipelineLayout.for_version` internals, current AWS docs beyond the review.
