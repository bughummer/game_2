# Trigger service report (review fixes, state machine generator, TriggerService)

Date 2026-12-28. Offline only. No AWS call, no commit, no deploy. No route, agent tool, IAM file or
watchdog was added. `tests/fixtures/pre_agent_surface.json` and the team/stream hunks were not touched.
Line endings kept per file (`layout.py` and the design doc stay CRLF, the rest LF).

## Step A: review fixes (`docs/trigger_slices_review.md`)

| Finding | Change |
|---|---|
| F1 | `_check_trigger_id` in `ml_engine/io/layout.py`. `TriggerLayout.for_trigger` and `trigger_incoming_filter` raise `ValueError` (so does `trigger_matches_incoming`). `trigger_prefix_problems` returns "trigger_id must be ..." as its only problem. |
| F7 | The id is checked with `re.fullmatch`. `TRIGGER_ID_PATTERN` moved to `layout.py`; `contracts/pipeline.py` imports it (same name, same value). |
| F4 | Reserved first folder of an output prefix: `seen`, `failed`, `rejected`, `runs`, `trigger.json`. **Side effect:** the old test default `output_prefix = triggers/<id>/runs/` is now refused. The service default is `triggers/<id>/results/`. |
| F3 | `TriggerRecord` has a `model_validator(mode="after")` that calls `trigger_prefix_problems`, so a record read from S3 is checked again. |
| F5 | Each prefix segment must match `[A-Za-z0-9._=-]+`. Space, control characters, `%` escapes and non-ASCII are refused. The suffix must match `\.[A-Za-z0-9._-]+`. |
| F2, F9 | Design text fixed (module name; settings count). The job name text was fixed again in Step B, see below. |
| Related | `TriggerLayout.run_request` pointed at `runs/<hash>/request.json`, but the scoring job reads `<artifact base>/scoring/<scoring_id>/request.json`. It now returns `ExperimentLayout(base=run_base).scoring_request(run_hash)`, with the run hash as scoring id. Without this the job would not find its request. |

Tests: `tests/backend/test_trigger_slice1.py` 39 -> 63 passed (bad ids `..`, ``, `a/b`, `abc\n` and more on every helper; fullmatch; reserved folders; odd characters; unsafe records do not load).

## Step B: state machine generator

`backend/orchestration/trigger_machine.py`, `build_trigger_machine(settings, record, pipeline, *, conditional_claim=False)` returns the ASL (Standard, JSONPath). Input is one normalised event `{bucket, key, etag, size, version_id}` (`TRIGGER_INPUT_PATHS`, `TRIGGER_INPUT_TEMPLATE` for the rule target's input transformer).

States: Prepare (run hash) -> ClaimDoc -> ClaimHead (`seen/<hash>`; not found -> ClaimPut; found -> AlreadySeen) -> CheckSize (headObject) -> SizeOk (over `max_file_mb` -> RejectDetail -> PutRejected -> `rejected/<hash>.json`) -> CopyInput (copyObject to `runs/<hash>/input`, `CopySourceIfMatch` = event etag) -> BuildRequest -> PutRequest (`ScoringRequest` JSON where the job reads it) -> Score (`createProcessingJob.sync`) -> Done. Every Catch goes to FailDetail -> WriteFailed (`failed/<hash>.json`) -> EmitFailed (`mlf.trigger` / `ScoringFailed`) -> ScoringFailed (Fail).

Decisions:
- Job request: `build_scoring_request` (the same function `start_scoring` uses), `--artifact-base` = `TriggerLayout.run_base(hash)`, pseudo experiment id `trigger-<id>`, image = the pipeline's training image (or the stage image), tags `ml-factory:*` + `ml-factory:trigger` + `ml-factory:pipeline`.
- Retry only `SageMaker.ThrottlingException` and `SageMaker.ResourceLimitExceededException`, max 2, backoff 2.0. Task `TimeoutSeconds` = `MaxRuntimeInSeconds` + 300; machine `TimeoutSeconds` = + 1800.
- **Run hash = `States.Hash(bucket|key|etag|version_id, 'MD5')`** (32 hex). Step Functions cannot cut a SHA-256, and `job_name()` would hash a long name at build time, which a machine cannot repeat. So the job name is `mlf-trigger-<hash>` (44 chars; IAM scope `processing-job/mlf-trigger-*` still matches). MD5 is a dedupe key here, not a security boundary. Design sections 3 and 6 were updated.
- `conditional_claim=True` swaps head-then-put for `putObject` with `IfNoneMatch: *` (default off, marked `shortcut:` unverified).
- Only `layout.py` defines paths: the generator turns a layout URI that holds a placeholder into `States.Format(...)`.

Tests `tests/backend/test_trigger_machine.py`, 12 passed, golden `tests/fixtures/trigger_machine_golden.json`: golden ASL; all transitions resolve and every state is reachable; order of states; etag pin; size cap from the record; retry/timeout; conditional flag; loop safety (every S3 write key, evaluated with a root key prefix, never matches the incoming filter, with and without a suffix); the Score parameters, with the intrinsic functions evaluated, equal what `orchestrator.start_scoring` sends for the same inputs (minus job name, artifact base, scoring id, execution tag; plus the two trigger tags); the written request validates as `ScoringRequest` and sits at `ExperimentLayout.scoring_request`; image fallback.

## Step C: `TriggerService` (`backend/services/triggers.py`)

Injected: `settings`, `store`, `pipelines` (`PipelineService`, owner-scoped `get`), `events`, `stepfunctions`, `clock`. No `boto3` import. Raises `FeatureDisabledError` when `triggers_enabled` is false or a role/DLQ ARN is empty.
- `create`: validate (setting, pipeline of this owner, record and prefixes, caps, id unused, max per owner) -> write record `creating` -> `create_state_machine` -> `put_rule` (State DISABLED, anchored pattern) -> `put_targets` (role, input transformer, RetryPolicy 3 / 1 h, DLQ) -> `enable_rule` -> record `active`. Any failure: undo newest first (disable, remove target, delete rule, delete machine; a resource already gone is fine), record `failed`, `UpstreamError` with `details.left_over`.
- Rule pattern: `source aws.s3`, `Object Created`, bucket name, key `{"wildcard": "<root key>/triggers/<id>/incoming/*<suffix>"}` or `{"prefix": ...}` without a suffix.
- `pause` (no approval), `resume`, `update_version` (rewrites the machine, keeps `previous_version`, passing the previous version rolls back and swaps), `delete` (disable -> remove target -> optional stop of RUNNING executions -> delete machine -> delete rule -> delete the record; everything else under `triggers/<id>/`, including `runs/`, stays; repeatable), `get`, `list_triggers`, `reconcile(owner=None)` (reads only; reports `rule_missing`, `rule_state`, `rule_pattern`, `rule_target`, `machine_missing`, `record_state`, and with no owner `orphan_rule` / `orphan_machine` for `mlf-*`).
- `APPROVAL_REQUIRED = {create, resume, update_version, delete}` for the later tool slice; `pause` is not in it.
- Owner isolation: another owner's id gives `NotFoundError`, same as a missing id; an existing id is refused for everyone.

Tests `tests/backend/test_trigger_service.py`, 59 passed, with new doubles `tests/support/fake_triggers.py` (EventBridge and Step Functions, requests validated with botocore's service models like `fake_sagemaker`; moto not used). Covered: happy path and call order; machine = generated ASL; anchored pattern; target fields; failure injected at each of the 4 AWS steps and at the final record write with the exact undo order; a failing undo step; invalid input and caps; per-owner limit; disabled setting and missing ARNs (zero AWS calls); pause/resume/idempotence; update and rollback; delete order, `runs/` kept, stop only when asked, repeat after failure; owner isolation; reconcile drift, orphans, reads only. A mutation (undo in forward order) fails 3 tests.

## Run results (one process each)

`test_trigger_slice1.py` 63, `test_trigger_machine.py` 12, `test_trigger_service.py` 59, `test_scoring_job_spec.py` 6, `test_inherited_manifest.py` 4, `test_iam_policies.py` 21, `test_pipelines.py` 13: all passed. `ruff check .`: all checks passed. The full suite was not run. Inherited manifest: `layout.py` and `contracts/pipeline.py` changed only additively and the manifest test passes; `tests/inherited_manifest.json` was not edited.

## Files

Changed: `ml_engine/io/layout.py`, `ml_engine/contracts/pipeline.py`, `docs/pipeline_trigger_design.md`, `tests/backend/test_trigger_slice1.py`.
New: `backend/orchestration/trigger_machine.py`, `backend/services/triggers.py`, `tests/support/fake_triggers.py`, `tests/backend/test_trigger_machine.py`, `tests/backend/test_trigger_service.py`, `tests/fixtures/trigger_machine_golden.json`, this report.

## Not verified on AWS (all offline only)

- That Step Functions accepts the document: nested `States.Format` inside `States.Hash`, `States.Array` with `States.Format` items, objects with `.$` keys inside the `Tags` array of `Parameters`, `$$.State.EnteredTime`.
- Parameter names of the SDK integrations: `headObject`, `copyObject` (`CopySource`, `CopySourceIfMatch`, plain etag without quotes, no URL-encoding of keys with special characters), `putObject` (`IfNoneMatch`), the optimized `events:putEvents` with `Detail` as an object.
- Error names in `Catch`/`Retry` (`S3.NoSuchKeyException`, `S3.S3Exception`, `SageMaker.ThrottlingException`, `SageMaker.ResourceLimitExceededException`). A 403 on the claim head check is treated like "not seen".
- That the rule accepts `{"wildcard": ...}` for prefix plus suffix, and that the input transformer works for a missing `version-id` (non-versioned bucket).
- Whether the event's key is URL-encoded, `StopExecution` on a `.sync` job, duplicate events, IAM for the two roles (no IAM file exists).
- The conditional claim (`conditional_claim=True`).
- MD5 as the run hash across real uploads (collision risk is negligible; the key includes the etag).

## Not built

IAM files and the PassRole/wildcard test changes (owner decision 9), REST/MCP routes and agent tools (surface baseline stays frozen), approval view, watchdog (caps counting, auto-pause after N failures, DLQ depth, cap on executions), machine-side suffix guard (only the rule filters the suffix), raw-column header check, USD cap, smoke script. The caps `files_per_day` and `max_concurrent` are stored but nothing enforces them yet; only `max_file_mb` is enforced (in the machine). `output_prefix` is stored but unused (runs write under `runs/<hash>/`). `create` is not safe against two concurrent calls with the same id. A failed record counts toward the per-owner limit until it is deleted. Delete keeps `seen/` markers, so a reused id would skip files already seen.
