# Review: pipeline trigger design

Reviewed: `docs/pipeline_trigger_design.md` against the code, `.kiro/specs/pipeline-triggers` and AWS docs.
Date 2026-12-28. Review only. No source changed, nothing created in AWS.
Read for this review: `jobs/scoring/main.py`, `jobs/_common/runtime.py`, `backend/orchestration/sagemaker.py`,
`backend/services/analysis.py:259-345`, `backend/services/pipelines.py`, `ml_engine/io/layout.py` (pipeline part only),
`infra/iam/*.json`, `tests/infrastructure/test_iam_policies.py`, `tools_pipelines.py` (header only, see Not checked).

## Verdict

The pick (EventBridge -> Step Functions -> SageMaker) holds. Four design claims are wrong or misleading and one
IAM plan fails the existing policy test. Fix those before slice 2.

## Findings, by severity

### S1. The IAM plan breaks `test_passrole_is_scoped_to_sagemaker_only`
- `tests/infrastructure/test_iam_policies.py` (test `test_passrole_is_scoped_to_sagemaker_only`) loops over every `*_policy.json`.
  Any `iam:PassRole` statement must have `iam:PassedToService == sagemaker.amazonaws.com`.
- Design section 5 gives the control plane `iam:PassRole` on `mlf-trigger-events` and `mlf-trigger-machine`.
  Those roles are passed to `events.amazonaws.com` and `states.amazonaws.com`. The test fails.
- Fix: the test must change to allow a per-statement map (role ARN -> service) for those two roles, with the owner's
  approval of the test change. Do not hide the statements in a file that is not named `*_policy.json`; that is a bypass.
- Also missing from the design: `sagemaker:ListTags` and `sagemaker:AddTags` for `.sync`. The AWS page lists both on
  `"*"` ([connect-sagemaker](https://docs.aws.amazon.com/step-functions/latest/dg/connect-sagemaker.html)).
  `ListTags` on `*` fails `test_no_resource_is_a_bare_wildcard` unless it is added to `NO_RESOURCE_LEVEL_ACTIONS`
  (another test change) or scoped to `processing-job/mlf-*` (try this first; unverified that `.sync` accepts it).
- The design's tag condition on `CreateProcessingJob` is not needed. Existing policies scope by job name
  (`arn:aws:sagemaker:...:*/mlf-*` in `control_plane_policy.json` and `step_functions_policy.json`). `job_name()`
  already forces the `mlf-` prefix (`sagemaker.py:121-132`). Use a name scope: `processing-job/mlf-trigger-*`.
  A request-tag condition adds a failure mode (the condition key must match what the state sends) for no gain.
- KMS: if `ML_FACTORY_S3_KMS_KEY_ID` is set, the machine role needs the KMS statements from
  `infra/iam/sagemaker_job_kms_policy.json`, and the `PutObject` state must send the SSE parameters. The design says nothing.

### S2. Claim "scoring needs the experiment, so add `output_uri`" (design section 3 item 1, slice 2, question 4) is wrong
- The job does NOT need the source experiment. `jobs/scoring/main.py:49-51` reads model, config and preparation from
  `request.model_base` (the pipeline snapshot). Everything it writes (request, predictions, report, failure) goes through
  `layout = ExperimentLayout(base=args.artifact_base)` (`main.py:97,106,131`, `runtime.py:78-90`, `layout.py:345-355`).
- So a trigger can run the job unchanged with `--artifact-base s3://.../triggers/<id>/runs/<hash>` and a pseudo
  `--experiment-id trigger-<id>`. No `ScoringRequest.output_uri`, no job change, no manifest change. Predictions land at
  `<base>/scoring/<scoring_id>/predictions.csv`. An `output_uri` field would be dead: nothing in `main.py` reads one.
- What does depend on the experiment is the control plane path: `analysis.py:268` (`repository.get(pipeline.experiment_id)`
  raises if the experiment is deleted), `_start_side_job` (`sagemaker.py:472-505`) needs an `ExperimentRecord`, writes the
  execution record under the experiment, and `advance`/`_layout_for(experiment_id)` poll it. A triggered run does not go
  through these (the machine calls SageMaker directly), so triggered runs have NO ExecutionRecord and the status poller
  never sees them. Status must come from Step Functions plus the job's own `failure.json` / `scoring.json`.
- Consequence for the design: the "record the run under the trigger" idea is right. It needs only the artifact base trick above.
  Delete slice 2's `output_uri` item.

### S3. Dedupe by execution name is not a given (design section 3 items 1-2)
- Confirmed: `StartExecution` is idempotent for STANDARD only for the same name AND the same input while running; a closed
  execution or different input gives `ExecutionAlreadyExists`; the name is reusable 90 days after close
  ([StartExecution](https://docs.aws.amazon.com/step-functions/latest/apireference/API_StartExecution.html)). The design's
  "[unverified] 90 days" is confirmed.
- Problem: the design assumes the rule can set the execution name to `sha256(...)`. A normal EventBridge -> Step Functions
  target generates the name; a Stack Overflow answer says it is random
  ([question](https://stackoverflow.com/questions/64459069/how-can-i-define-step-function-execution-name-from-an-eventbridge-rule/79288038)).
  One AWS page I fetched documents a target `Name` parameter and batching
  ([eb-custom-bus-target-sfn](https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-custom-bus-target-sfn.html)). I could not confirm
  it in the PutTargets API reference, and it reads like a newer feature. STATUS: unverified. Do not build on it before an
  AWS smoke test of `PutTargets` with that parameter in this account.
- Also the design contradicts itself: key = `bucket+key+etag` (item 1) but name = `sha256(key)[:64]` (item 1 second sentence).
  The second would block a legitimate overwrite for 90 days (item 3 says overwrites must score again). Use the first.
- Safe fallback that does not depend on the name: the machine's first state does the claim (`seen/<hash>`), see S4.

### S4. The `seen/` lock and the "re-upload the same file" smoke test (design section 3 item 4, section 10)
- Multipart uploads have an ETag that is not the content MD5 and differs per upload even for identical bytes. A smoke test
  that re-uploads "the same file" through the browser (multipart above the part threshold) gets a new etag and WILL score
  again. Use a content hash from the job (not the etag) or limit the test to single-part files. Say so in the doc.
- S3 conditional write (`IfNoneMatch: *`) exists in the S3 API, but I did not verify that the Step Functions `s3:putObject`
  SDK integration passes that parameter. STATUS: unverified. Fallback with no new feature: `s3:headObject` on
  `seen/<hash>`; if absent, `putObject`. This has a race window (two events within milliseconds). With
  `MaxBatchSize`/random names that window is real, so accept at most one duplicate and keep the daily file cap.
- Versioning: the key is `bucket|key|etag|versionId`, but `versionId` is empty unless bucket versioning is on. Check the bucket.

### S5. The job reads the incoming file later than the event (data race, missing from design)
- Normal `start_scoring` pins the dataset by copying it under the experiment (`analysis.py:277`) so the file cannot change.
  The machine design passes `dataset_uri` pointing at `incoming/`. If the writer overwrites or deletes the file between the
  event and the job read (minutes later, after instance start), the job scores different data from what was hashed, and the
  `seen/` hash no longer describes it.
- Fix: first state `s3:copyObject` `incoming/<key>` -> `runs/<hash>/input` with `CopySourceIfMatch` = the event etag
  (fails closed on overwrite). Up to 5 GB per copy, within the 500 MB cap. Cost: one extra copy.
- Related: `start_scoring` also calls `validate_dataset` (file format and checks, `analysis.py:274`). The machine skips it.
  `ScoringRequest.file_format` is required (`contracts/scoring.py:26`); derive it from the suffix at create time and reject
  other suffixes in the rule. `passthrough_columns` default comes from the business context (`analysis.py:278-282`):
  resolve it once at `create_trigger` and store it in the record.

### S6. The schema check: job fails fast, but not early, and the header check has a trap (design section 4 item 3, question 2)
- CONFIRMED the job rejects missing feature columns: `jobs/scoring/main.py:61-67`, error `FEATURE_COLUMNS_MISSING`,
  names up to 50 columns, writes `scoring/<id>/failure.json` via `run_entrypoint` (`runtime.py:97-103`, `layout.py:354`).
- It is not cheap: by that point the instance has started and pulled the image, read `experiment_config` and `preparation`,
  loaded the whole file into memory (`main.py:58`), and run `_derive`. The model is NOT loaded yet (`main.py:75-76`), so the
  design's wording "before loading the model" is true. Billed time is instance start + file load, not "a few minutes" in
  general; it scales with file size.
- Trap: `_derive` (`main.py:59`) adds derived columns BEFORE the check, so `usable_features` (which
  `PipelineVersion.feature_columns` copies, `pipelines.py` save) contains derived names that are not in the raw file.
  A Lambda or state header check against `feature_columns` would reject good files. It must compare against the raw
  inputs: `feature_columns` minus derived names, plus the source columns the derived features need (from `config.derived_features`).
  Better: put the required raw column list into the pipeline record at save time (additive) or keep the check in the job.
- The job also does not check dtypes, extra columns or an empty-after-NA file. The design should not call that a "schema check".
- The design's separate `rejected/<hash>.json` marker is redundant for job-side failure: the job already writes `failure.json`
  under its artifact base. Only machine-side rejections (size, suffix) need the marker.

### S7. Retry and job-name rules (design section 6)
- `ProcessingJobName` must be unique. The design's retry on throttling is fine, but the name must be derived from the
  execution (`job_name()` hashes to 63 chars with `mlf-` prefix, `sagemaker.py:121-132`), and a retry after a half-created
  job re-sends the same name (safe). A new execution after a closed one never reuses a name; good.
- `.sync` failure from the job: a failed job makes the task fail with `States.TaskFailed`; the design's Catch is correct.
  What happens to the SageMaker job when `StopExecution` is called on a `.sync` task: STATUS unverified in this review
  (I did not find the sentence in the pages I fetched). Test it in the smoke run; if it does not stop the job, add
  `stop_processing_job` to the delete/pause path (the control plane already has `StopProcessingJob`, `sagemaker.py:565`).

## Checks of the [unverified] AWS facts

| # | Claim | Verdict | Source |
|---|---|---|---|
| 1 | Object Created fires after multipart completes | CONFIRMED. The event's `reason` can be CompleteMultipartUpload. Part uploads are a separate event type, so a rule on `Object Created` ignores them. | [S3 EventBridge](https://docs.aws.amazon.com/AmazonS3/latest/userguide/EventBridge.html) |
| 2 | Execution name reuse after 90 days; closed = refused | CONFIRMED, with the same-input rule (see S3) | [StartExecution](https://docs.aws.amazon.com/step-functions/latest/apireference/API_StartExecution.html) |
| 2b | Rule can set a chosen execution name | UNVERIFIED, conflicting sources (S3 above) | links in S3 |
| 3 | S3 conditional put via the SDK integration | STILL UNVERIFIED | none found |
| 4 | Rule target DLQ and retry policy | CONFIRMED (DLQ per target, standard SQS only, same region, retry fields `MaximumRetryAttempts` and `MaximumEventAgeInSeconds`). Added fact the design missed: with the API (`PutTargets`) the queue policy is NOT added for you; an admin must attach `sqs:SendMessage` for `events.amazonaws.com`, with `aws:SourceArn` = `rule/mlf-*`. Permission errors go straight to the DLQ with no retry. | [EventBridge DLQ](https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-rule-dlq.html) |
| 5 | `.sync` permissions | PARTLY WRONG in the design. The AWS example needs `sagemaker:ListTags` and `AddTags` on `*`, `iam:PassRole` (to sagemaker), and events `PutTargets/PutRule/DescribeRule` on the managed rule `StepFunctionsGetEventsForSageMaker...Rule`. Design has the events part and PassRole, not the tag actions. Existing `step_functions_policy.json` has `AddTags` scoped to `mlf-*` and no `ListTags`. | [connect-sagemaker](https://docs.aws.amazon.com/step-functions/latest/dg/connect-sagemaker.html) |
| 6 | Tag condition on CreateProcessingJob | NOT NEEDED (S1); not verified | |
| 7 | UpdateStateMachine and executions in flight | CONFIRMED: running executions keep the old definition and role. NEW caveat: executions started within a few seconds after the update may still use the old definition. | [UpdateStateMachine](https://docs.aws.amazon.com/step-functions/latest/apireference/API_UpdateStateMachine.html) |
| 8 | No per-machine concurrency cap | PLAUSIBLE; the API has `ExecutionLimitExceeded` at the account level only. Not verified further. | StartExecution page |

## Gaps the design missed (loops, double scoring, cost, cancel)

1. Loop guard is fine in structure (separate `incoming/` and `predictions/`, anchored prefix). Add: enabling EventBridge on the
   bucket sends events for ALL prefixes (job outputs, snapshots, sessions) to the default bus. It costs little but the
   rule must filter on `detail-type` + bucket + key prefix + suffix, and the doc must say the default bus then carries every
   artifact write. Check that no other rule on that bus matches broadly.
2. Output inside the run base (S2) means failures and predictions of one file sit under `runs/<hash>/`. A trigger delete must
   not delete them. Say what happens to `runs/` on delete (keep).
3. Same-name file re-delivered by a writer that overwrites in place every hour (a "latest.csv" pattern): every overwrite is a new
   etag and a new job. The daily cap is the only brake; the cap overshoots by one poll (design says so). Consider a minimum
   interval per trigger.
4. No ExecutionRecord for triggered runs (S2): the existing status poller, cost ledger and budget guard do not see them.
   The design says USD cap comes later; until then those jobs are invisible to `enforce_budget`. State this on the approval card.
5. S3 lifecycle: the artifact bucket has a lifecycle rule (work log 2026-12-25). I did not read it. If it expires `incoming/`
   or `runs/` early, a late job can miss its input. Check the rule's prefixes against `triggers/`.
6. Cancel: `delete_trigger` should disable the rule first, then drain or stop executions, then delete the machine and the rule.
   Order matters or a final event starts a run on a half-deleted machine (rule target removed before the machine).
7. The sweeper is not built (audit item 3). A triggered job that outlives its execution (S7) is limited only by
   `MaxRuntimeInSeconds` (3600 s default). Keep that bound explicit in the machine and add `TimeoutSeconds`.
8. Settings: the design adds ten settings. The roles/DLQ ARNs are needed. The five default-cap settings can be fields in
   the trigger record only; fewer knobs.

## Is Step Functions the right pick for a corporate-hosted server?

| Option | Verdict |
|---|---|
| Step Functions Standard (design) | Keep. No inbound path to the host, no code to package, runs with the server off, native `.sync`. Cost: two roles, a managed rule, ASL JSON that duplicates job-spec details (needs the golden test the design plans). |
| Lambda | Only worth it for the header check or hashing. It adds packaging and a role, and a Lambda that starts the job cannot wait for it without paying for idle time. Add it later if the header check must be cheap (S6). |
| SQS + server poller | Fallback only. Loses events never; but nothing scores while the server is down, and the poller needs the server role to read the queue. It fits the "admin will not allow rules or machines" case, as the design says. |
| API destination to the server | Rejected correctly. |

Recommendation unchanged: Step Functions direct. Conditions: the target `Name` question (S3) and the stop-on-StopExecution question (S7)
get an AWS smoke test before any claim is repeated as fact.

## Corrected owner decisions

| # | Decision | Was | Now |
|---|---|---|---|
| 1 | Target | Step Functions direct | Same, with a smoke test for execution naming and for job stop on `StopExecution` |
| 2 | Trigger records in S3 | S3 | Same |
| 3 | Daily cost cap | Count cap now | Same, and say on the card that triggered runs are not in the budget guard (gap 4) |
| 4 | Auto-pause after N | Yes, 3 | Same |
| 5 | Schema check | Job-side now | Job-side now, plus ONLY a raw-column list (not `feature_columns`) if a header check is ever added (S6) |
| 6 | Pause without approval | Yes | Same |
| 7 | Other buckets | No | Same |
| 8 | SNS | Later | Same |
| 9 NEW | Change `test_passrole_is_scoped_to_sagemaker_only` and the wildcard test for the two trigger roles | not listed | Owner must approve the test change (S1) |
| 10 NEW | Copy the incoming file to `runs/<hash>/input` with `CopySourceIfMatch` | not listed | Yes (S5) |
| 11 NEW | Run the job with `--artifact-base` under the trigger, no `output_uri` | `output_uri` field | Drop `output_uri`; no job or manifest change (S2) |
| 12 NEW | Admin: attach the DLQ queue policy for `rule/mlf-*` | not listed | Add to the admin ask list |

## Not checked

- `tools_pipelines.py` body: I only read the header and class lines. Its approval classification and tool outputs are not reviewed.
- `PipelineLayout.for_version` internals and `copy_object` behaviour; only `layout.py` constants and `pipelines.py` were read.
- The rest of `ScoringRequest` fields after `file_format`, `jobs/_common/environment.capture`, `load_dataset` size limits.
- The bucket's lifecycle rule and versioning state (not readable offline).
- Not verified at all: tag-condition behaviour, S3 conditional put through Step Functions, `.sync` stop-on-stop, target `Name` support.
- No AWS call was made.
