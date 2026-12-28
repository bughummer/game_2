# Trigger fix round report (findings of the two trigger-service reviews)

Date 2026-12-28. Offline only: no AWS call, no commit, no push, no deploy.
Inputs: `docs/trigger_service_review_fable.md` (M1, S1-S11, N1-N8) and `docs/trigger_service_review.md`
(S1-S11, notes). Neither review file was edited. `tests/fixtures/pre_agent_surface.json` and
`tests/inherited_manifest.json` were not edited (no inherited engine file was touched: `layout.py` and
`contracts/pipeline.py` are unchanged in this round).

One correction to the brief: the repo does have commits (`git log` shows `fd21f24`). The trigger files
are untracked, so there is no git diff for them. Nothing was committed.

Names used below: "Fable" = `trigger_service_review_fable.md`, "base" = `trigger_service_review.md`.
New tests are in `tests/backend/test_trigger_fixes.py` unless another file is named.

## 1. M1: the key, bucket and etag reached the machine through an unescaped template

Status: **fixed**.

What changed:
- `backend/services/triggers.py` `_target`: the rule target sends `InputPath: "$.detail"`. There is no
  `InputTransformer` and no template any more (`TRIGGER_INPUT_PATHS` and `TRIGGER_INPUT_TEMPLATE` are
  removed; `TRIGGER_INPUT_PATH` replaces them). EventBridge hands the `detail` object over as JSON, so
  no value is pasted into text.
- `backend/orchestration/trigger_machine.py`: the machine starts with `Guard` (a Choice state). An
  event passes only when `$.bucket.name` equals the artifact bucket and `$.object.key` matches
  `<root key>/triggers/<id>/incoming/*<suffix>`. Anything else goes to the Fail state
  `NotForThisTrigger`, before any S3 call. `*` and `\` in the literal part are escaped (`_match_literal`).
- Every S3 call of the machine uses the artifact bucket as a fixed value. No state reads a bucket
  from the input any more (`CheckSize` and `CopyInput` did).
- `HasVersion` / `Versioned` / `Unversioned`: a missing or null `version-id` becomes `""`, so an
  unversioned bucket does not break `Prepare` (also Fable N7).

Tests (all pass; reverting the change makes them fail, see section 6):
- `test_the_target_passes_the_event_detail_and_uses_no_input_template`
- `test_a_hostile_key_reaches_the_machine_as_the_same_string` (7 keys: `"`, `\`,
  `a","bucket":"other-bucket","key":"pipelines/secret.csv`, `"}],"x":[{"y":".csv`, space `+` `%41`
  `?versionId=1`, `'` with `{}`, non-ASCII with a newline). Each key goes through the service's real
  target and the generated machine. Asserted: the walk reaches `ClaimHead`, the state has exactly the
  fields `bucket, key, etag, hash, claim`, and bucket, key and etag equal what was sent.
- `test_an_event_for_another_bucket_or_key_ends_before_any_s3_call` (10 cases)
- `test_an_event_without_a_key_or_an_etag_is_refused`
- `test_a_trigger_without_a_suffix_takes_any_file_in_its_own_folder_only`
- `test_no_s3_call_takes_its_bucket_from_the_input`
- `test_the_version_id_is_optional_and_part_of_the_hash`
- `test_a_star_or_backslash_in_the_root_key_is_literal_in_the_guard`

How the tests model AWS: EventBridge is modelled as "`InputPath` selects a part of the event and sends
it as JSON". The machine is not executed by Step Functions; a small walker in the test file follows
its Choice and Pass states as the States Language defines them and stops at the first Task.

Nearby inputs that reach the same code:

| Input | Where it goes | Tested | How |
|---|---|---|---|
| object key | `Guard`, hash, claim body, `CheckSize` key, copy source, request `source_uri` | yes | 7 hostile keys arrive unchanged; 10 outside keys are refused |
| bucket | `Guard` only; every S3 call uses the fixed artifact bucket | yes | another bucket is refused; no state has `Bucket.$` |
| etag | hash, claim body, `CopySourceIfMatch` | yes | an etag with `"` arrives unchanged; a missing etag is refused |
| version id | hash only | yes | missing, null and present |
| prefix (root key) | `Guard` pattern, every write key | yes | `_match_literal` with `*` and `\`; a root key with `'` and `{}` in `test_reserved_characters_in_the_root_key_are_escaped_in_every_path` |
| suffix | `Guard` pattern | yes | `a.txt` is refused for a `.csv` trigger; a trigger with no suffix takes any name in `incoming/` only |
| trigger id | `Guard` pattern, every path | yes | an id that starts the same (`churn-daily-2`) and another trigger are refused. The id itself is limited to `[a-z0-9-]` by `layout.py` (slice 1 tests) |
| CopySource | `CopyInput` | partly | the expression text is pinned. It is **not evaluated**: no JSONata engine runs offline (section 2, G) |
| size | no longer read from the event (`CheckSize` asks S3) | n/a | |

Limit of the claim: "cannot read outside the trigger's prefix" is proven for the Choice logic and for
the parameters the generator emits. Whether Step Functions and S3 behave as the docs say is not
checked (section 7).

## 2. Should-fix items (one list for both reviews)

| # | Finding | Status | Change | Tests |
|---|---|---|---|---|
| A | Duplicate check fails open (Fable S5; base S9) | fixed | `ClaimHead` treats only `S3.NoSuchKeyException` as "not seen". `S3.S3Exception` goes to the new Choice `ClaimError`: only `Status Code: 404` in the cause claims the file; 403, 500 and the rest fail the run. Conditional mode: only `Status Code: 412` is a duplicate | `test_only_a_missing_marker_lets_the_head_check_claim_the_file`, `test_only_a_failed_precondition_makes_the_conditional_claim_a_duplicate` |
| B | A duplicate that passes the race is written as a failure (base S1; Fable S5 effect) | fixed | `Score` catches `SageMaker.ResourceInUseException` first and ends in `AlreadySeen` | `test_a_job_name_that_is_in_use_ends_as_a_duplicate_not_as_a_failure` |
| C | A failed file cannot be retried (Fable S7; base S2) | **partly fixed** | A failure in `CheckSize`, `PutRejected`, `CopyInput` or `PutRequest` goes through `MarkRelease`, and after `WriteFailed` the new `ReleaseClaim` deletes `seen/<hash>`. A rejected (too big) file also gives the claim back (`ReleaseRejected`). **Not fixed:** a file whose job ran and failed keeps its claim, because the job name `mlf-trigger-<hash>` is used up. That file needs a new name or new content | `test_a_failure_after_the_claim_and_before_the_job_gives_the_claim_back`, `test_a_failure_of_the_claim_or_of_the_job_keeps_the_claim`, `test_a_rejected_file_keeps_no_claim` |
| D | One invalid record breaks create and list for every owner (Fable S4; base S4) | fixed | `_load` reads a record and catches the validation error. `_records` skips it. `reconcile` reports `record_unreadable` (to its owner and to the operator). `get` raises `ConflictError` ("delete the trigger") for the owner and `NotFoundError` for anyone else. `delete` works on it | `test_a_record_that_no_longer_validates_does_not_break_the_other_triggers`, `test_the_owner_can_delete_a_record_that_no_longer_validates`, `test_a_record_that_is_not_json_is_reported_to_the_operator_only` |
| E | `_records` lists `runs/`, `seen/`, `failed/` (base S4; Fable N4) | fixed | `store.list_prefixes(triggers/)` (S3 delimiter) and one read of `trigger.json` per folder | `test_the_records_are_found_without_listing_runs_seen_or_failed` |
| F | `get` not behind the enabled check (base S10); pause and delete refuse while disabled (Fable S3) | fixed, in Fable's direction | Only `create`, `resume` and `update_version` need the switch and the three ARNs. `pause`, `delete`, `get`, `list_triggers` and `reconcile` work while triggers are off, so a running rule can always be stopped. The module docstring says so | `test_a_running_trigger_can_be_read_paused_and_deleted_while_triggers_are_off` (switch off, empty DLQ ARN, empty events role ARN); `test_what_starts_spend_refuses_while_triggers_are_disabled` in `test_trigger_service.py` (renamed and changed) |
| G | `CopySource` is built from the raw key (Fable S9; base notes) | fixed in the document, **unverified** | `CopyInput` is now one JSONata state: `CopySource` = artifact bucket + `/` + each key segment through `$encodeUrlComponent`. JSONPath has no URL-encode function. The fallback is in a `shortcut:` comment | `test_the_copy_source_is_the_artifact_bucket_and_the_url_encoded_key` (pins the text only) |
| H | Undo registered only after the call returns (base S6) | fixed | Each undo step is registered before its call. The machine undo looks the machine up by name when no ARN came back | `test_a_call_that_fails_after_it_took_effect_is_undone_too` (4 steps); `test_a_failure_at_any_create_step_undoes_everything_in_reverse` in `test_trigger_service.py` (expected call lists changed) |
| I | Undo deletes a rule or machine that was there before (Fable S8) | fixed | `create` calls `describe_rule` and `list_state_machines` first and refuses with `ConflictError` when the name is in use. Nothing is written or changed then | `test_create_refuses_a_rule_name_that_is_in_use_and_leaves_the_rule_alone`, `test_create_refuses_a_machine_name_that_is_in_use_and_leaves_the_machine_alone`, `test_create_stops_when_aws_cannot_say_whether_the_name_is_free` |
| J | Two concurrent creates with one id (base S5) | **not fixed** | Only documented: `shortcut:` note in the module docstring (one backend process; use a conditional S3 write before running replicas). Item I narrows it: the second create is refused once the first one's rule exists | none |
| K | Empty `ImageUri` (Fable S1) | fixed | The service resolves the image the way manual scoring does (`resolve_stage_image`, injected as `image_resolver`) when the pipeline recorded none, and refuses create with `ValidationError` when there is none. `build_trigger_machine` takes `image_uri` and raises `ValueError` with no image | `test_the_generator_refuses_to_build_a_machine_without_an_image`, `test_create_uses_the_image_manual_scoring_would_use`, `test_create_refuses_a_trigger_with_no_job_image` |
| L | `file_format` validation (Fable S2) | fixed | Only `csv`, `tsv`, `parquet`. A suffix ending in `.gz` is refused | `test_create_refuses_a_format_the_scoring_job_cannot_read` (7 cases), `test_create_accepts_the_formats_the_scoring_job_reads` |
| M | SSE on the machine's S3 writes (Fable S6) | fixed | `ServerSideEncryption` (and `SSEKMSKeyId` when set) on the four `putObject` states and on `copyObject`; not on head or delete | `test_every_write_of_the_machine_sends_the_encryption_settings` |
| N | Missing role permissions (Fable S10; base S9) | fixed in the design text only | `docs/pipeline_trigger_design.md` section 5 now lists `events:PutEvents`, `s3:GetObject` and `s3:DeleteObject` on `triggers/*/seen/*`, `s3:ListBucket`, the tagging actions, and for the control plane `states:ListStateMachines`, `events:ListRules`, `events:ListTargetsByRule`. No IAM file exists yet, so there is nothing to test | none |
| O | `FailedEntryCount` (base S7; Fable S11) | fixed | The `put_targets` check now has a test. `_remove_target` checks the count too and tolerates only "already gone" | `test_a_target_that_eventbridge_refuses_rolls_the_create_back`, `test_a_target_that_could_not_be_removed_stops_the_delete`, `test_a_target_that_is_already_gone_does_not_stop_the_delete` |

Test gaps the reviews name:

| Gap | Status | Test |
|---|---|---|
| `update_version` restore branch; restore hides the first error (Fable S11, N3; base notes) | fixed | Both paths raise `UpstreamError` and keep the first error as the cause. `test_update_version_puts_the_machine_back_when_the_record_cannot_be_saved`, `test_update_version_keeps_the_first_error_when_the_machine_cannot_be_put_back` |
| Pagination in `_machines`, `_stop_executions`, `_orphans` (Fable S11) | test added (code was right) | `test_the_list_calls_follow_the_next_token`; the fakes now page (`page_size`) |
| `_escape` / `_format` with `'`, `{`, `}` (Fable S11) | test added (code was right) | `test_reserved_characters_in_the_root_key_are_escaped_in_every_path` |
| Record without `machine_arn`, machine still in AWS (Fable S11) | test added (code was right) | `test_update_and_delete_find_the_machine_by_name_when_the_record_has_no_arn` |
| `reconcile` stops at the first error (Fable S11) | fixed | One finding `check_failed` per trigger. `test_reconcile_goes_on_when_aws_refuses_a_read_for_one_trigger` |
| `reconcile` does not compare role, input, DLQ (Fable S11) | fixed | New finding `rule_target_settings`. `test_reconcile_reports_a_target_whose_input_role_or_queue_was_changed` (4 cases) |
| `reconcile` does not compare the machine definition or the machine role (Fable S11) | **not fixed** | none |
| Duplicate delivery (base) | covered by B | |
| Timeout after a call took effect (base) | covered by H | |
| `get` while disabled (base) | covered by F | |
| A key with a space in the copy (base) | text only, see G | |
| Golden file for `conditional_claim=True` (Fable S11) | **not added** | The conditional path has two shape tests, no golden file |
| Suffix `.CSV` and `..csv` (base) | **not fixed** | The rule is in `ml_engine/io/layout.py` (inherited file); left alone |
| Two creates with one id (base) | not fixed, see J | |

## 3. Nits and notes

| Finding | Status | Note |
|---|---|---|
| Fable N3 raw store errors in `update_version` | fixed | see the gap table |
| Fable N4 | fixed | item E |
| Fable N6 `TypeError` for a non-string id | fixed | `test_an_id_that_is_not_a_string_is_just_not_found` |
| Fable N7 `Prepare` fails without `version_id` | fixed | section 1 |
| Base note: the record's `trigger_id` is not compared with its path | fixed | `test_a_record_stored_under_another_id_is_not_found` |
| Base S11 `reconcile(owner=None)` has no caller check | noted | The docstring now says a route or tool must never pass `None` for a normal user. Nothing can enforce it until a route exists |
| Fable N1 `@@HASH@@` inside user strings | not fixed | harmless today |
| Fable N2 `delete` accepts a record in `creating` | not fixed | it is also how a crashed create is cleaned up |
| Fable N5 delete order | not changed | no practical difference |
| Fable N8 manifest note | not changed | `tests/inherited_manifest.json` was not touched |
| Base notes: `SageMaker.ThrottlingException` name, `_array_item` braces, `update_version` column check, other `mlf-*` resources shown as orphans | not fixed | need AWS or an owner view |

## 4. Open, left for the owner (as the brief says)

- `files_per_day` and `max_concurrent` are stored and not enforced (base S3). Do not switch triggers
  on in a shared setup before something enforces them.
- `output_prefix` is stored and shown but unused (base S8).
- Retry of a file whose job failed (item C). One way: put the event's `sequencer` into the run hash.
  Then every upload is its own run and only a repeated delivery of one event is a duplicate. That
  changes design section 3 (the same bytes uploaded twice would score twice), so it is an owner choice.

## 5. Behaviour a reviewer should know changed

- The machine's input is now the S3 event `detail` object, not `{bucket, key, etag, size, version_id}`.
  No trigger was ever deployed, so nothing needs migrating.
- With the design's old role (no `s3:ListBucket`, no read on `seen/`), every file now **fails**
  (closed) where it used to pass the claim (open). The role list in the design was extended (item N).
- The machine role also needs `s3:DeleteObject` on `seen/` and `events:PutEvents`. The control plane
  needs `states:ListStateMachines` for `create`.
- `create` makes two reads (`describe_rule`, `list_state_machines`) before it writes anything.
- A failed create now also sends the undo call for the step that failed (it may have taken effect).
- `get` raises `ConflictError` for the owner's own damaged record.
- `TriggerService` has a new optional argument `image_resolver`; `build_trigger_machine` has
  `image_uri`. `tests/fixtures/trigger_machine_golden.json` was regenerated (29 states, was 19).

## 6. What was run

All with `.venv\Scripts\python`, one pytest process at a time, `-p no:cacheprovider`.

| Run | Result |
|---|---|
| `pytest tests/backend/test_trigger_fixes.py` (new) | 79 passed |
| `pytest tests/backend/test_trigger_machine.py` | 12 passed |
| `pytest tests/backend/test_trigger_service.py` | 59 passed |
| `pytest tests/backend/test_trigger_slice1.py` | 63 passed |
| `pytest tests/test_inherited_manifest.py` | 4 passed |
| `pytest tests/test_architecture_boundaries.py` | 779 passed |
| `pytest tests/backend/test_scoring_job_spec.py` | 6 passed |
| `pytest tests/backend/test_pipelines.py` | 13 passed |
| `ruff format --check` on the 6 touched Python files | already formatted |
| `ruff check` on the same 6 files | All checks passed |
| `ruff check .` (whole repo) | All checks passed |

Failing-first check. A script took each fix out alone (one text replacement in the source), ran the
tests named for it in `test_trigger_fixes.py` as one pytest process, and put the file back (the
SHA-256 of the file was compared after each one). 32 reverts, 32 gave exit code 1 with failing tests,
0 unexpected. The script was a scratch file outside the repo and is not kept.

| Reverted fix | Tests that then fail |
|---|---|
| M1: input template back in the target | 8 |
| M1: `Guard` default goes on instead of failing | 13 |
| M1: `CheckSize` takes the bucket from the input | 1 |
| M1: `version-id` required | 2 |
| G: copy source key not encoded | 1 |
| A: `S3.S3Exception` counted as "not found" | 1 |
| A: any status code accepted in `ClaimError` | 2 |
| B: no catch for "job name in use" | 1 |
| C: claim never released | 1 |
| C: rejected file keeps the claim | 1 |
| M: no SSE on writes | 2 |
| K: generator accepts no image | 1 |
| K: service ignores the resolver | 1 |
| L: format allow-list off | 4 |
| L: `.gz` check off | 3 |
| F: `pause` gated again | 3 |
| F: `delete` gated again | 3 |
| D: a bad record raises | 3 |
| E: deep listing back | 1 |
| H: rule undo registered after the call | 1 |
| H: machine not looked up by name | 1 |
| I: name check off | 3 |
| O: `put_targets` count ignored | 1 |
| O: `remove_targets` count ignored | 1 |
| gap: machine not put back in `update_version` | 1 |
| gap: restore error hides the first | 1 |
| gap: `reconcile` stops at the first error | 1 |
| gap: target settings not compared | 4 |
| note: record id not compared with its path | 1 |
| N6: non-string id | 3 |
| pagination: next token ignored | 1 |
| M1: guard literal not escaped | 1 |

## 7. What was not run or not verified

- The full test suite (only the eight files in section 6 were run).
- Anything on AWS. New points that only AWS can confirm, on top of the list in
  `docs/trigger_service_report.md`:
  - that a target with `InputPath: $.detail` starts the machine with the `detail` object;
  - `Choice` with `IsPresent`, `IsString`, `StringMatches` and the path `$.object['version-id']`;
  - one state with `"QueryLanguage": "JSONata"` inside a JSONPath machine, its `Arguments`, `Output`
    and the `Output` of its `Catch`, and `$encodeUrlComponent`. If Step Functions refuses it, machine
    creation fails for every trigger; the fallback is the `shortcut:` comment at `CopyInput`;
  - the text `Status Code: 404` / `412` in the error cause, and the error names
    `S3.NoSuchKeyException` (for `headObject`) and `SageMaker.ResourceInUseException`. If the 404 text
    is different, every file fails at the claim (closed, visible in `failed/`);
  - `deleteObject` through the SDK integration, and the SSE parameter names on `putObject` / `copyObject`.
- The JSONata expressions were not evaluated; the tests compare their text. The test helper that
  reads a JSONata key only handles string literals joined by `&`.
- The walker in the test file is my reading of the States Language, not Step Functions.
- No IAM file was written, so item N has no test.
- `resolve_stage_image` with a real SageMaker SDK lookup was not called; the tests inject the resolver.

## 8. Files changed

Changed:
- `backend/orchestration/trigger_machine.py`
- `backend/services/triggers.py`
- `tests/support/fake_triggers.py` (`fail_after`, `respond`, `page_size`)
- `tests/backend/test_trigger_machine.py` (evaluator reads nested paths, `States.Hash` and the JSONata
  key; five assertions follow the new shape)
- `tests/backend/test_trigger_service.py` (four tests follow the new behaviour: call order with the
  name check, input path, undo lists, the disabled switch; two of them were renamed)
- `tests/fixtures/trigger_machine_golden.json` (regenerated from the generator)
- `docs/pipeline_trigger_design.md` (section 3 note, section 5 role list; line endings kept CRLF)

New:
- `tests/backend/test_trigger_fixes.py`
- `docs/trigger_fixes_report.md` (this file)

Not touched: `ml_engine/io/layout.py`, `ml_engine/contracts/pipeline.py`, `tests/inherited_manifest.json`,
`tests/fixtures/pre_agent_surface.json`, both review files, every IAM file.

Skipped or at risk: the full suite, all AWS behaviour, and the JSONata copy state (text-pinned only).
