# Independent review: trigger fixes F1-F9, state machine generator, TriggerService

Date 2026-12-28. Read-only. Target: `docs/trigger_service_report.md` and the files it names.
Written before reading `docs/trigger_service_review.md`; the comparison is at the end.

## What was run (offline, one process at a time)

| Check | Result |
|---|---|
| `pytest tests/backend/test_trigger_slice1.py` | 63 passed |
| `pytest tests/backend/test_trigger_machine.py` | 12 passed |
| `pytest tests/backend/test_trigger_service.py` | 59 passed |
| `ruff check` on the 8 trigger source and test files | All checks passed |
| Mutation named in the report (undo oldest first, patched in memory by a pytest plugin) | 3 failed, 56 passed, as claimed |
| Probe script (in-memory fakes, no AWS, no repo write) | results quoted under each finding as "Probe:" |

Not run: `ruff check .` for the whole repo, the full suite, and the four other files the report lists
(`test_scoring_job_spec.py`, `test_inherited_manifest.py`, `test_iam_policies.py`, `test_pipelines.py`).
Nothing here was checked on AWS. One AWS behaviour was checked in the AWS docs (M1).

**Files edited after the report.** The report is stamped 12:16:36. `ml_engine/io/layout.py` (12:19:49),
`backend/orchestration/trigger_machine.py` (12:19:51) and `backend/services/triggers.py` (12:19:58)
were written after it; the tests and the golden file are older (12:08 to 12:15). The files are
untracked or uncommitted, so I cannot see what changed. The test counts still match the report, so
the edit was probably formatting, but every finding in those three files may come from that later edit.

## Must-fix (before triggers are enabled anywhere)

### M1. The object key reaches the machine through an input template that does not escape it
- Where: `backend/orchestration/trigger_machine.py:43-46` (`TRIGGER_INPUT_TEMPLATE`, `"key":"<key>"`),
  used by `backend/services/triggers.py` `_put_target`. The machine then trusts the input:
  `trigger_machine.py:187` (`headObject` on `$.bucket` / `$.key`) and `:231` (`CopySource` from
  `$.bucket` / `$.key`). No state checks that `$.bucket` is the artifact bucket or that `$.key` is
  under `incoming/`.
- Evidence: the AWS guide says EventBridge does not escape values taken by the input path when it
  fills the template ([Common issues with transforming input](https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-transform-target-input.html#eb-transform-input-issues)).
  An S3 key may contain `"` and `\`. The rule only requires the prefix and the suffix, so a file
  named `a","bucket":"other","key":"path/x.csv` matches.
- Effect, lower bound (certain from the docs): a key with `"` or `\` gives broken JSON, the target
  call fails, and the file goes to the DLQ with no `failed/` marker.
- Effect, upper bound (not verified on AWS): if the result still parses, the uploader chooses
  `bucket`, `key` and `etag` of the machine input. The machine role would then copy and score any
  object it can read (another owner's `incoming/` file under the design's policy, any object in the
  bucket under a policy shaped like `infra/iam/step_functions_policy.json`) and write the
  predictions into the uploader's `runs/`.
- Fix: send no transformer (the whole event, or `InputPath: $.detail`) and read `$.bucket.name`,
  `$.object.key`, `$.object.etag` in `Prepare`. Add a machine-side guard on bucket and key prefix.
  The report lists only a "machine-side suffix guard" as not built.
- Tests: `test_the_target_has_retry_dead_letter_queue_role_and_the_input_transformer` checks one
  path of the map and nothing about the template.

## Should-fix

### S1. A machine with an empty image is created when no image is configured
- Where: `trigger_machine.py:353` passes `pipeline.training_image_uri`; `sagemaker.py:154` falls
  back to `settings.stage_image_uri`, which is empty by default. Manual scoring resolves the stock
  image first (`sagemaker.py:789`, `resolve_stage_image`).
- Probe: `stage_image_uri=""` and a pipeline with no recorded image give `ImageUri: ''`,
  `settings.problems()` is `[]`, and `TriggerService.create` returns state `active`.
- Effect: every file fails at `createProcessingJob` after its `seen/` marker is written.
- The report says "image = the pipeline's training image (or the stage image)". That holds only
  when `ML_FACTORY_STAGE_IMAGE_URI` is set. `test_a_pipeline_without_a_recorded_image_uses_the_configured_stage_image`
  covers only that case, and every service test uses a pipeline without an image plus a set stage image.
- Fix: resolve the image in the service (same resolver as manual scoring) and refuse create when none resolves.

### S2. Create accepts file formats the scoring job cannot read
- Where: `triggers.py:339` accepts any `file_format` string and any suffix `detect_format` knows.
  The job reads only csv, tsv and parquet (`ml_engine/io/dataset.py:116-124`) and downloads the
  file as `dataset` with no extension (`dataset.py:99`), so gzip is not detected.
- Probe: `.xlsx`, `.json`, `.csv.gz`, `file_format="bogus"` and `suffix=None, file_format="xlsx"`
  all return an `active` trigger.
- Effect: each file starts a processing instance and then fails. Design 4.4 says other suffixes are rejected.
- Fix: allow csv, tsv, parquet only; refuse `.csv.gz` until the loader handles it.

### S3. Switching triggers off blocks pause and delete while the rules keep running
- Where: `triggers.py:197` (`pause`), `:241` (`delete`), `:296` (`_require_enabled`). `get` (`:264`) is not gated.
- Probe: with a live trigger and `triggers_enabled=False`, `pause` and `delete` raise
  `FeatureDisabledError`, `get` returns `active`, and the rule in the fake is still `ENABLED`.
- Effect: the setting does not stop spend, and it removes the two calls that do. The same happens
  when one of the three ARNs is emptied.
- `test_everything_refuses_while_triggers_are_disabled` asserts this behaviour on a rig with no
  trigger, so it does not show the consequence. The report's "raises FeatureDisabledError when
  `triggers_enabled` is false" is not true for `get`.
- Fix: let `pause` and `delete` (and reads) work when disabled; refuse only create, resume and update.

### S4. One invalid record breaks the service for every owner
- Where: `triggers.py:378` (`_records`) and `:269` (`get`). `read_model_if_exists` catches only
  "not found". The F3 validator (`ml_engine/contracts/pipeline.py:98-107`) and the stricter F4/F5
  rules make an old or hand-edited record fail to load.
- Probe: one bad `trigger.json` makes `list_triggers` (both owners), `create`, `reconcile` and
  `get` raise `pydantic_core.ValidationError`.
- Effect: a record written by slice 1 code with `output_prefix = triggers/<id>/runs/` (now refused,
  per the report's F4 note) would do this. `delete` cannot remove it either, since it calls `get`.
- Fix: skip and log an unreadable record in `_records`, report it in `reconcile`, and let an
  operator delete it.

### S5. The duplicate check fails open, and the planned IAM makes that permanent
- Where: `trigger_machine.py:54` puts `S3.S3Exception` in the "not found" list; `:176` sends it to `ClaimPut`.
- `S3.S3Exception` is every S3 error (403, 500, throttling). `docs/pipeline_trigger_design.md:132`
  gives the machine role `GetObject` only on `triggers/*/incoming/*` and the snapshots, so the head
  check on `seen/<hash>` would always answer 403 and every duplicate event would pass the claim.
- Effect: the duplicate reaches `Score`, the job name `mlf-trigger-<hash>` is taken, the task fails,
  and the machine writes `failed/<hash>.json` and a `ScoringFailed` event for a file that scored
  correctly. A later watchdog would count it as a failure.
- With `conditional_claim=True` (`:165`) the same error name goes to `AlreadySeen`: a 403 or 500 on
  the claim drops the file as a success with no marker.
- The report says only "A 403 on the claim head check is treated like not seen". Unverified on AWS:
  the error names.
- Fix: grant `GetObject` on `triggers/*/seen/*` (and `s3:ListBucket` so a missing key is a 404),
  catch only the not-found name, and treat "job name already used" in `Score` as a duplicate.

### S6. S3 writes of the machine send no encryption parameters
- Where: `trigger_machine.py:115-117` (`s3` helper) and the `copyObject` parameters at `:229-233`.
- Probe: with `s3_sse="aws:kms"` and a key id, `ClaimPut`, `PutRejected`, `CopyInput`, `PutRequest`
  and `WriteFailed` carry no `ServerSideEncryption` or `SSEKMSKeyId`. The job still gets both in its environment.
- `docs/pipeline_trigger_design.md:140-141` requires them. The report does not list this as not built.
- Effect: the copied input file is stored with the bucket default, not the configured key; a bucket
  policy that demands the header would refuse every write.

### S7. A failed run cannot be retried with the same file
- Where: `ClaimPut` writes `seen/<hash>` before any work; no failure path removes it, and the job name is the hash.
- Effect: in a bucket without versioning, the same bytes under the same key give the same hash, so
  a re-upload ends in `AlreadySeen`. This includes transient failures: capacity errors are retried
  twice, after 20 s and 40 s (`trigger_machine.py:282`), and `max_concurrent` is not enforced, so a
  burst over the instance quota fails for good.
- The report mentions `seen/` only for a reused trigger id.
- Fix or decide: release the claim on failures before `Score`, or document "rename to retry".

### S8. Create can overwrite and then delete a rule or machine it did not create
- Where: `triggers.py:150` checks only the S3 record; `_put_rule` (`:428`) is an upsert; undo deletes by name (`:160-166`).
- Probe: a rule `mlf-churn-daily` exists with no record, `put_targets` fails, and the undo deletes
  the rule that was there before. The real `CreateStateMachine` returns the existing ARN for an
  identical request, so the same applies to a machine.
- Reachable through an orphan (reconcile reports them but nothing blocks create) and through the
  concurrent create the report already names.
- Fix: refuse create when `describe_rule` finds the name, or undo only what this call created.

### S9. `CopySource` is built from the raw key
- Where: `trigger_machine.py:231`. S3 expects a URL-encoded copy source and reads `?versionId=` from it.
- Effect: a file name with a space, `+`, `%`, `?` or non-ASCII characters fails the copy or names
  another object; the etag pin makes a wrong copy unlikely. The report lists this as unverified, but
  file names with spaces are common, so I count it as a defect to fix, not only a smoke-test item.

### S10. Machine role permissions the design does not list
- `EmitFailed` (`trigger_machine.py:314`) needs `events:PutEvents` on the default bus. Its `Catch`
  swallows the error, so a missing permission is silent.
- `ClaimHead` needs `GetObject` on `seen/` (see S5). `copyObject` needs the tagging actions when the
  source has tags. No IAM file exists yet, so this is input for that slice.

### S11. Tests that are missing or weak
- `update_version` restore branch (`triggers.py:231-234`): no test. Probe: it works (the record
  stays at v1, the machine is put back, two update calls) and raises a bare `OSError`.
- Pagination in `_machines` (`:502`), `_stop_executions` (`:512`) and `_orphans` (`:571`): the fakes
  never return a next token.
- `_escape` / `_format`: no test with `'`, `{`, `}` or `\` in the root key. Probe: the output is
  correct (`it\'s\{a\}/...`), and the test evaluator reads it back.
- `delete` and `update_version` when the record has no `machine_arn` but a machine is left in AWS
  (`_find_machine_arn`): no test.
- `_remove_target` (`:461`) ignores `FailedEntryCount`; `_put_target` checks it.
- `reconcile` compares rule state, pattern and target ARN only. A changed machine definition,
  machine role, target role, input transformer or DLQ is not drift. It also stops at the first
  error that is not "gone" (`_drift`), so one denied call hides every other trigger.
- The golden file covers the default machine only, not `conditional_claim=True`.

## Nits

- N1. `_HASH = "@@HASH@@"` (`trigger_machine.py:49`) is searched in user-controlled strings too.
  Probe: a passthrough column `a@@HASH@@b` becomes `States.Format('a{}b', $.hash)`, and a model name
  the same. Harmless, but use a placeholder that validated input cannot contain, or convert only known fields.
- N2. `delete` accepts a record in `creating` (probe), so it can run against a create in progress.
- N3. `update_version` and `delete` raise raw store errors (`OSError`) while AWS errors become
  `UpstreamError`; in `update_version` a failing `_pipelines.get(old)` hides the first error.
- N4. `_records` reads every owner's record on each `create` and `list_triggers`.
- N5. Delete order is disable, remove target, stop, delete machine, delete rule; design section 6
  says stop before remove target. No practical difference.
- N6. `get` raises `TypeError` for a non-string id (`re.fullmatch`), not `NotFoundError`.
- N7. `Prepare` has no `Catch`; an input without `version_id` fails with no `failed/` marker.
- N8. `tests/inherited_manifest.json` was last written at 11:30 (slice 1), consistent with "not
  edited". Its note for `contracts/pipeline.py` does not mention the new validator.

## Report claims

Supported by what I ran: the three test counts, ruff on the trigger files, the mutation result, no
`boto3` import in the service, no IAM file change for triggers (the only diff in
`infra/iam/control_plane_policy.json` is a Bedrock action), the job request test against
`start_scoring`, the request path under `ExperimentLayout.scoring_request`.

Not supported or incomplete:
- The image fallback (S1) and "refuses everything while disabled" (S3, `get`).
- "Not built" omits the SSE parameters (S6), the format allow-list (S2) and the retry limit (S7).
- "Not verified on AWS" treats the input transformer as a question about a missing `version-id`
  only; the escaping problem (M1) is documented behaviour.
- `ruff check .` and four of the seven test files were not rerun by me.

## Injection into ASL

No injection found in the generator itself. User and operator strings go into the document either
as plain JSON values (never under a `.$` key) or through `_escape`, which handles `\`, `'`, `{` and
`}` in the right order; request bodies use `States.JsonToString`, not string joins. The trigger id,
suffix and prefix segments are restricted by `layout.py:619-634`, and `rule_pattern` refuses `*` in
the root key. The open inputs are the run-time ones: M1 and S9.

## Comparison with baseline (`docs/trigger_service_review.md`)

Read only after everything above was written. Baseline verdict: no must-fix, eleven should-fix.

**About the late file edits.** The baseline says it ran mutations on temporary copies and restored
them, with matching hashes. Its mutation table names `layout.py`, `trigger_machine.py` and
`triggers.py`, the same three files stamped 12:19. That restore is the likely cause of the
timestamps, so the later-edit caveat at the top probably does not apply. I cannot prove it.

### Found by both

| Topic | Here | Baseline |
|---|---|---|
| A duplicate reaches `Score` and is written as a failure | S5 (through the fail-open head check) | S1 (through the head-then-put race) |
| A failed file cannot be retried by uploading it again | S7 | S2 (adds: also a rejected file after the cap is raised) |
| One invalid record breaks `create` and listing for every owner | S4 (probe run) | S4, second half |
| `S3.S3Exception` hides real errors in both claim modes | S5 | S9 |
| `get` is not behind the enabled check | S3 | S10 |
| `CopySource` is not URL-encoded | S9 | Notes 2 |
| Create and undo can remove another caller's resources | S8 (pre-existing rule, probe run) | S5 (two concurrent creates) |
| The `update_version` restore can hide the first error | N3, S11 | Notes 3 |
| `reconcile` reports other `mlf-*` resources as orphans | considered, not listed | Notes 3 |

### Only here

- M1 as a security finding: the AWS guide states that input path values are not escaped, and the
  machine trusts `bucket`, `key` and `etag` from that input. The baseline mentions only that a `"`
  "may produce broken JSON" and lists it as unconfirmed.
- S1: empty `ImageUri` when no stage image is configured (probe run).
- S2: xlsx, json, csv.gz and arbitrary `file_format` strings are accepted (probe run).
- S3, main point: with triggers switched off, `pause` and `delete` refuse while the rules stay enabled.
- S6: no SSE parameters on the machine's S3 writes, against design lines 140-141.
- S10: `events:PutEvents` for `EmitFailed`, and `GetObject` on `seen/`, are missing from the design's
  role list. The baseline asks for `s3:ListBucket` only; under the design's policy the head check
  would still get 403 for an existing marker.
- S11: untested pagination, no escaping test, `_remove_target` ignores `FailedEntryCount`,
  `reconcile` does not compare the definition, roles, transformer or DLQ and stops at the first error.
- N1 (placeholder inside user strings), N2 (delete during `creating`).
- The report's mutation claim (undo in forward order fails 3 tests) was reproduced here.

### Only in the baseline

- S3: `files_per_day` and `max_concurrent` are not enforced. I treated this as disclosed by the
  report and did not list it; the baseline's advice (do not enable on a shared setup before the
  watchdog exists) is right.
- S4, first half: `_records` calls `list_uris` on `triggers/`, which lists every object including
  `runs/`, `seen/` and `failed/`. I checked `ml_engine/io/s3.py:97-108` afterwards: confirmed, no
  delimiter. My N4 saw only the per-record reads and understated this. It belongs in should-fix.
- S6: an undo step is registered only after its call returns, so a timeout after the call took
  effect leaves a resource with no undo. I missed this.
- S7: the `FailedEntryCount` check in `_put_target` has no test (shown by mutation). I looked at the
  other side (`_remove_target`) and missed this one.
- S8: `output_prefix` is stored and shown but unused. Disclosed by the report; I did not list it.
- S11: a later route must not pass `owner=None` to `reconcile` for a normal user.
- Notes: suffix `..csv` passes; `.CSV` is case-sensitive in the rule; `SageMaker.ThrottlingException`
  may not be a real error name; `_array_item` does not escape braces; the record's `trigger_id` is
  not compared with its path; `update_version` does not check the new version's columns; four more
  mutations with their results.

### Disagreements

1. **Severity.** The baseline has no must-fix. I rate M1 must-fix before the feature is enabled:
   the lower bound (files with `"` or `\` go to the DLQ) follows from documented behaviour, and the
   upper bound is a cross-owner read through the machine role. The upper bound is unverified on AWS.
2. **Direction of the `get` fix.** The baseline suggests gating `get` too. I suggest the opposite for
   `pause`, `delete` and reads: they must work when triggers are off, or the switch cannot stop spend.
3. **"The repo has no commits."** It has (`git log` shows `fd21f24` and earlier). `git diff --
   ml_engine/io/layout.py` against HEAD shows 155 added lines and no removed line, so "additive
   only" for `layout.py` is checked by the diff, not only by the manifest test.
4. **Pseudo experiment id.** The baseline lists it as unverified. I read `jobs/scoring/main.py`:
   `run_scoring` uses `experiment_id` only for the environment capture and the report, and loads the
   model from `request.model_base`. I did not read `jobs/_common/runtime.py` (`run_entrypoint`), so
   this is mostly, not fully, confirmed offline.
5. **Brace escaping in `_array_item`.** The baseline calls it a small nit; I agree it is harmless
   today (the non-hash items are fixed strings and the validated trigger id) and did not list it.
