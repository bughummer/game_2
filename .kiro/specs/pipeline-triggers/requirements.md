# Requirements Document

Saved pipelines and S3-upload triggers: freeze a trained model as a named, versioned pipeline, score
new files with it on SageMaker, and optionally score every file that lands in an S3 folder
automatically. Design: `design.md`. Status: DRAFT; open questions at the end of `design.md` are
assumed answered as stated in "Assumptions" below until the owner decides.

## Introduction

Training saves a fitted preprocessing pipeline and a model per experiment, and a batch scoring job
exists, but nothing exposes scoring and there is no named, reusable pipeline. This feature adds
(1) saved pipelines, (2) a manual scoring tool, and (3) triggers: EventBridge -> Step Functions ->
SageMaker scoring job. No real-time endpoint is created (platform rule).

All platform invariants hold: SageMaker-only compute; S3-only artifacts; every number from the
engine; the model never sees raw rows, storage URIs, signed URLs or credentials; artifact paths
only in `ml_engine/io/layout.py`; environment read only in `backend/config.py`; inherited files
change only additively with a manifest update; default tests run offline.

## Glossary

- **Pipeline_Version**: an immutable record naming a trained model, its feature columns, its
  training image and its frozen configuration hash.
- **Trigger**: a rule that scores each new file in one S3 folder with one Pipeline_Version.
- **Incoming_Folder / Predictions_Folder**: the watched and the output S3 prefixes of a Trigger.
- **Trigger_Run**: one Step Functions execution caused by one uploaded file.

## Assumptions (until the owner answers design.md open questions)

- Owner answer (2026-12-22): an administrator can switch on EventBridge notifications for the
  artifact bucket. Not yet confirmed: whether the control-plane role may create `mlf-*` rules and
  state machines.
- Pipeline_Version keeps its own copy of the artifacts (a retrain clears the experiment's copies).
- Folders live inside the artifact bucket. Other buckets are out of scope.
- Defaults: 20 files per day, 500 MB per file per Trigger.
- No failure notification beyond the failure marker in S3.

## Requirements

### Requirement 1: Save a pipeline

**User story:** As a user, I want to save a trained model under a name, so that I can score new data
with it later.

1. WHEN the user asks to save a model that finished training with a primary metric, THE Platform
   SHALL create Pipeline_Version `<name>` with the next integer version.
2. THE Pipeline_Version SHALL record experiment id, model name, problem type, feature columns,
   target column, training image URI, frozen configuration hash, primary metric and value, creator
   and time.
3. THE Platform SHALL never change a stored Pipeline_Version. A change SHALL create a new version.
4. IF the model has not finished training, THEN THE Platform SHALL refuse with a clear reason.
5. THE Platform SHALL keep its own copy of the fitted preprocessing, model, configuration and
   environment in the Pipeline_Version, so a retrain of the experiment does not change it.
6. THE Platform SHALL let the user list and read their own Pipeline_Versions and no one else's.

### Requirement 2: Score a file on demand

1. WHEN the user asks to score a session dataset with a Pipeline_Version, THE Platform SHALL start
   the existing scoring job on the pipeline's training image and return at once.
2. THE operation SHALL be a costly call and need the user's approval with a cost estimate.
3. THE scoring job SHALL not re-fit anything and SHALL not need the target column.
4. IF the file lacks a feature column, THEN THE job SHALL fail with `FEATURE_COLUMNS_MISSING`.
5. THE result SHALL show the prediction summary read from the scoring report, never computed by the
   model.

### Requirement 3: Create a trigger

1. WHEN the user asks for automatic scoring, THE Platform SHALL create a Trigger for one
   Pipeline_Version with an Incoming_Folder, a Predictions_Folder, an optional file suffix and caps.
2. THE Platform SHALL always need the user's approval to create, resume or delete a Trigger, in
   every mode including Autopilot. The approval SHALL show pipeline and version, folders, suffix,
   caps and estimated cost per file.
3. THE Predictions_Folder SHALL NOT be inside the Incoming_Folder. THE Platform SHALL refuse
   overlapping folders.
4. THE Platform SHALL create the state machine, then the rule, then the target. IF any step fails,
   THEN THE Platform SHALL undo the earlier steps and mark the Trigger `failed`.
5. THE Platform SHALL name every AWS object `mlf-...`, tag it with the trigger id, and use IAM that
   allows actions only on `mlf-*` objects.
6. IF EventBridge notifications are off for the bucket, THEN THE Platform SHALL refuse and say what
   an administrator must switch on. THE Platform SHALL NOT change bucket notification settings.

### Requirement 4: Run on upload

1. WHEN a matching file is created in the Incoming_Folder, THE Platform SHALL score it once and
   write predictions and a scoring report under the Predictions_Folder or the experiment's
   scoring path.
2. THE scoring id and the execution name SHALL be derived from bucket, key and version or etag, so a
   repeated event does not score the file twice.
3. THE Trigger SHALL use the same processing-job parameters as on-demand scoring, built by one
   shared function.
4. A Trigger_Run SHALL have a time limit and a SageMaker maximum runtime.
5. IF a Trigger_Run fails, THEN THE Platform SHALL write the scoring failure marker.
6. A file over `max_file_size_mb` SHALL be skipped with a failure marker, not scored.

### Requirement 5: Cost control

1. EACH Trigger SHALL have `max_files_per_day`. WHEN the count of Trigger_Runs in the last 24 hours
   reaches it, THE Platform SHALL disable the rule and mark the Trigger `paused_by_cap`.
2. THE approval text SHALL state that the cap is checked on an interval and may be exceeded a
   little.
3. THE user SHALL be able to pause, resume and delete a Trigger at any time. Delete SHALL remove the
   rule, target, state machine and record, and SHALL keep existing predictions.

### Requirement 6: Visibility and recovery

1. THE user SHALL be able to list Triggers and see recent Trigger_Runs, status and counts.
2. ON server start and on list, THE Platform SHALL report an `mlf-*` object without a record and a
   record without its object. IT SHALL report them and SHALL NOT delete anything by itself.
3. THE Platform SHALL write an audit entry for every create, pause, resume and delete.
4. THE agent SHALL touch only pipelines and triggers linked to its session and owned by the user.

### Requirement 7: Permissions and contracts

1. THE Platform SHALL add IAM policy and trust files under `infra/iam/` for the control plane and
   for two new roles (events invoke, state machine). No new statement SHALL use `Resource: "*"`
   beyond the existing allowed list.
2. THE new contracts SHALL be versioned Pydantic models. Any change to an inherited file SHALL be
   additive and recorded in `tests/inherited_manifest.json`.
3. THE two new role ARNs SHALL be settings read only in `backend/config.py`.

### Requirement 8: Tests

1. THE default suite SHALL run offline with fakes, botocore Stubber or moto.
2. THE suite SHALL cover: overlap refusal, deterministic ids, create and delete rollback at every
   step, immutability, approval in every mode, golden state machine JSON, IAM scope.
3. A real-AWS smoke test SHALL be opt-in behind `ML_FACTORY_AWS_TESTS=1`.
