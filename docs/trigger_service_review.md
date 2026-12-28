# Review: trigger review fixes, state machine generator, TriggerService

Reviewer: independent worker, 2026-12-28. Read-only. No source or test changed, no commit, no AWS call.
Checked against `docs/trigger_service_report.md`, `docs/pipeline_trigger_design.md`, AWS docs.

## Verdict

No must-fix that breaks the offline contract. Four should-fix items matter before the first real AWS run
(S1 to S4). The ASL cannot be proven valid offline; what I could confirm and what I could not is in Notes.

Run results (one file per process, `-p no:cacheprovider`): `test_trigger_slice1.py`, `test_trigger_machine.py`,
`test_trigger_service.py`, `tests/test_inherited_manifest.py` all pass. `ruff check ml_engine backend tests/support
tests/backend/test_trigger_service.py` is clean. Temp copies used for mutations were restored; file hashes match.

## Must-fix

None.

## Should-fix

**S1. A duplicate event creates a false failure.** `backend/orchestration/trigger_machine.py:140-175` (ClaimHead then ClaimPut).
Head-then-put is not atomic. EventBridge delivers at least once, so two executions can pass the claim together.
Both reach `Score` with the same job name `mlf-trigger-<hash>` (line 356). The second `createProcessingJob` fails with a
job-already-exists error. That error is not retried, goes to `Catch States.ALL`, and writes `failed/<hash>.json`,
emits `ScoringFailed`, and (later) counts toward auto-pause, although the first run is fine. Fix: in the Score `Catch`,
treat the "already exists" error as success of the duplicate (route to `AlreadySeen`), or use the conditional claim after a smoke test.

**S2. A failed or rejected file can never be retried by uploading it again.** `trigger_machine.py:140-175`.
`seen/<hash>` is written before the work. If the copy or job fails, the marker stays. The same bytes at the same key
give the same etag (single-part), so the same hash, so `AlreadySeen`. A SageMaker job name cannot be reused either.
Same for a file rejected as too big after the owner raises `max_file_mb`. Fix: delete `seen/<hash>` in `WriteFailed`
(and in `PutRejected`), and pick a new job name (add an attempt counter) or tell the owner to change the file.
At least state this on the approval card.

**S3. Caps are stored but not enforced.** `backend/services/triggers.py:211-216` (record caps), `trigger_machine.py` (only `max_file_mb`).
`files_per_day` and `max_concurrent` do nothing, so one bulk upload starts one job per file. The report says so. Do not switch
`ML_FACTORY_TRIGGERS_ENABLED` on anywhere shared until the watchdog exists, or put a hard
`MaxConcurrency`-style guard in the machine/rule.

**S4. Record listing is recursive and one bad record breaks it for everyone.**
`triggers.py:371-380` (`_records`) calls `store.list_uris(triggers/)`, which lists every object under it
(`ml_engine/io/s3.py:98-107`, no delimiter), including all of `runs/`, `seen/`, `failed/`. Cost grows with every scored file, and
`create`, `list_triggers` and `reconcile` all call it (`create` at line 152). `ObjectStore` already has `list_prefixes`; use it, then read
`trigger.json` per folder. Also `read_model_if_exists` raises when a record no longer validates (for example an old record
whose `output_prefix` is now reserved). One such file makes `create` fail for every owner. Catch the error per record and report it in `reconcile`.

**S5. Concurrent `create` with the same id.** `triggers.py:150` then `:156` (`exists` then `write_model`). Two calls both pass.
`create_state_machine` with the same name, definition and tags is idempotent and returns the same ARN, so the second call
may succeed, and if the other fails its undo deletes the first one's machine and rule. Same race for the per-owner limit
(line 152). The report names this. Low odds with generated ids (uuid suffix), real with a caller-chosen `trigger_id`. Fix: an S3 conditional
write for the record, or a per-id lock in the single process; at least document "one process".

**S6. Undo does not cover a call that fails after it took effect.** `triggers.py:158-168`. Each undo entry is added only after its
call returns. A timeout on `create_state_machine` or `put_rule` leaves a resource with no undo and no recorded ARN. `reconcile`
shows it as an orphan only for operators (owner `None`). Fix: register the undo before the call (the steps already tolerate "gone"),
which also makes `FAILED` records safe to delete.

**S7. `put_targets` failure path is untested.** `triggers.py:458` (`FailedEntryCount`). Mutation `if False:` there: all 59
service tests still pass. Add a fake response with `FailedEntryCount: 1` and assert rollback.

**S8. `output_prefix` is stored, shown and checked, but not used.** `triggers.py:~305` sets `results/`; every output goes to
`runs/<hash>/...` (`trigger_machine.py`). An owner will look in `results/`. Either remove the field from the model view for now or
use it. The loop guard on it is moot today, but keep it for when it is used.

**S9. Catch on `S3.S3Exception` hides real errors.** `trigger_machine.py:54, 130, 165`. In `ClaimHead`, any generic S3 error (a 403 from a
missing `s3:ListBucket`, a 500, throttling) is read as "not seen" and the file is claimed. In the conditional claim,
the same error name routes to `AlreadySeen`, so an access error silently drops every file. The report notes the 403 case. At minimum, the
IAM slice must grant `s3:ListBucket` on the artifact bucket to the machine role, or every head returns 403 instead of 404.

**S10. `get` is not behind the enabled check.** `triggers.py:264`. It reads S3 when triggers are off. The report claims zero AWS calls on
the disabled path; that holds for create, pause, resume, update, delete, list and reconcile, not for `get`. Either gate it or say so.

**S11. `reconcile(owner=None)` has no caller check.** `triggers.py:278`. It lists every owner's records and ARNs. Correct for an operator;
the later route/tool must not pass `None` for a normal user. Add this to the tool slice checklist.

## Notes

### 1. Layout and contract fixes (`ml_engine/io/layout.py`, `ml_engine/contracts/pipeline.py`)

- The trigger id check runs on every helper: `for_trigger` (line 713), `trigger_incoming_filter` (645), `trigger_matches_incoming` (via the filter),
  `trigger_prefix_problems` (680). `fullmatch` closes the trailing newline hole. Pydantic's `pattern=` uses a regex engine where `$` does not accept
  `\n`.
- Loop rule, bypass attempts that all failed (refused or harmless): `results/incoming/` (allowed, not under the trigger's own `incoming/`, correct),
  `//`, `..`, `.`, `%`, space, backslash, `://`, a leading `/`, `trigger.json/`, `Seen/` (S3 is case-sensitive, so it is a different key, fine), the
  output equal to or containing `incoming/`. The only writes outside `runs/` are `seen/`, `rejected/`, `failed/`; none can match
  `triggers/<id>/incoming/`. Other triggers cannot match, because the prefix ends in `/`.
- Small gaps, not loops: `suffix` `..csv` passes `_SUFFIX` (`layout.py:633`); suffix `.CSV` is accepted but the rule is case-sensitive, so `X.CSV` is ignored;
  `trigger_matches_incoming` returns True for a key containing `..` (S3 keys are literal, harmless); the rule matches all of `incoming/` including
  subfolders, while `input_prefix` could be deeper (the service always sets plain `incoming/`).
- The record's own `trigger_id` is not compared with the id in its path (`triggers.py:264-275`). Only the service writes it, so low risk.
- `model_copy(update=...)` skips validators (`triggers.py:~100, 370`). The changed fields are not prefixes, so safe today.
- Inherited manifest: `tests/test_inherited_manifest.py` passes with `tests/inherited_manifest.json` untouched. I did not find a removed or edited line in the
  trigger parts of `layout.py`; the repo has no commits, so I could not diff against HEAD. Treat "additive only" as checked by the test only.
- `TriggerLayout.run_request` now equals `ExperimentLayout.scoring_request(run_hash)`; the machine test covers it.

### 2. State machine (`backend/orchestration/trigger_machine.py`)

Confirmed in AWS docs:
- Reserved characters in intrinsics are `'`, `{`, `}` and `\`, escaped with a backslash. `_escape` (line 58) does this and `json.dumps` doubles the backslash. Source: [Intrinsic functions](https://docs.aws.amazon.com/step-functions/latest/dg/intrinsic-functions.html). Small nit: `_array_item` (line 71) does not escape `{}` in literal strings; the docs list them as reserved everywhere. No current value has braces.
- `States.Format` takes `{}` placeholders and as many arguments as placeholders; `States.JsonToString`, `States.Array` and `States.Hash` exist. SageMaker optimized integration names `SageMaker.AmazonSageMakerException` and `SageMaker.ResourceLimitExceededException` appear in the AWS example ([SageMaker integration](https://docs.aws.amazon.com/step-functions/latest/dg/connect-sagemaker.html)).

Not confirmed (the pages I fetched did not state it; still open for a smoke test):
- `SageMaker.ThrottlingException` as an error name (line ~55 `_RETRY_ERRORS`). The documented generic one is `SageMaker.AmazonSageMakerException`. If the name is wrong, throttling is not retried.
- Nesting `States.Format` inside `States.Hash`, `States.Format` items inside `States.Array`, and `.$` keys inside objects in the `Tags` array.
- `S3.S3Exception` / `S3.NoSuchKeyException` for a missing `headObject` key; `IfNoneMatch` on `putObject`; `Detail` as an object in `events:putEvents`.
- `CopySourceIfMatch` with an unquoted etag. The EventBridge S3 event gives the etag without quotes; S3 matches entity tags with or without quotes in `If-Match` style headers as far as I know, but I could not confirm it for copy. Bench it with a real copy.
- Key encoding: a key with a space or `+` or `%` in `CopySource` (line 232 uses plain `bucket/key`) needs URL-encoding for S3 copy. Such a file fails and goes to `failed/`. An input transformer value holding `"` or `\` may produce broken JSON; the event then goes to the DLQ.
- Missing `version-id` on an unversioned bucket in the input transformer (line 43 template).

Other findings:
- Every S3 write key is outside `incoming/`: `seen/`, `rejected/`, `failed/`, `runs/<hash>/input`, `runs/<hash>/scoring/<hash>/request.json`, and the job's artifact base is `runs/<hash>`. The test evaluates them with a root key prefix.
- Score matches manual scoring: the request comes from `build_scoring_request`, the test compares to `start_scoring` for the same inputs. I did not run a real job. Unverified: the scoring entrypoint accepts the pseudo experiment id `trigger-<id>` without an experiment record.
- Run hash: `States.Hash(... , 'MD5')` of `bucket|key|etag|version_id` (32 hex). Job name `mlf-trigger-<32 hex>` is 44 characters, inside the 63-character limit. Safe as a dedupe key: collisions would only hide the attacker's own upload. The name is not per trigger, so the IAM scope `processing-job/mlf-trigger-*` is shared by all triggers; fine, but it cannot separate triggers. On timeout the `.sync` task has to stop the job, so the machine role needs `sagemaker:StopProcessingJob` in the IAM slice.
- Timeouts: task `runtime + 300`, machine `runtime + 1800`. Two retries of `Score` after a throttle fit inside this because a throttled create returns at once.
- A 403 on `ClaimHead` is treated as "not seen" (see S9). Size is checked by `headObject` on the current key, and the copy is pinned to the event etag, so an overwrite between the two fails the copy instead of scoring other data. Good.

### 3. TriggerService (`backend/services/triggers.py`)

- Create undo order is correct: disable, remove target, delete rule, delete machine (lines 160-168 reversed). The rule is created `DISABLED` and enabled last.
  Failed record is written after the undo; a failing undo is reported in `details.left_over`.
- Failed records count toward the owner limit (line 152) and block the id (line 150) until `delete`. `delete` works on them (the machine is found by name when `machine_arn` is empty). Acceptable; the owner needs a message. 
- Delete order: record to `DELETING`, disable, remove target, optional stop, delete machine, delete rule, delete record (lines 237-261). Repeatable. `runs/`, `seen/`, `failed/` stay. A reused caller-chosen id then skips files already seen, and the same job names would clash; generated ids avoid this.
- Delete with `stop_running=False` leaves running executions. In-flight EventBridge retries (up to 1 h) hit a deleted machine and go to the DLQ, which is intended.
- Owner isolation: `get` returns the same `NotFoundError` for a missing id and another owner's id; the pipeline lookup is owner-scoped; `create` for an existing id of another owner says "already exists", which tells the other owner the id exists (small information leak; the design accepts it).
- Disabled setting and empty ARNs: `_require_enabled` is the first call in every public method except `get` (S10), so no AWS call is made.
- `reconcile` calls only `describe_*`, `list_*`. Orphan search uses the name prefix `mlf-` and reports other `mlf-*` rules or machines in the account as orphans (an operator report only). No other code in the repo creates `mlf-*` machines or rules today.
- Approval set `{create, resume, update_version, delete}` matches the design (section 9, decision 10); `pause` is outside it. It is a constant only; nothing enforces it yet.
- `update_version` rewrites the machine first and the record second, and tries to restore the machine when the record write fails (line 233). The restore itself can raise and hide the first error. It also does not check that the new version has the columns the record expects.
- `seen/` markers on id reuse: see S2 and Delete above.

### 4. Tests

Mutations (each reverted byte for byte, hashes checked):

| Mutation | Result |
|---|---|
| `runs` removed from reserved names (`layout.py`) | 2 tests fail |
| `for_trigger` without the id check | 2+ tests fail |
| `CopySourceIfMatch` removed (`trigger_machine.py:232`) | 2 tests fail (golden, etag pin) |
| owner check removed in `get` (`triggers.py:~270`) | 1 test fails |
| `FailedEntryCount` check disabled (`triggers.py:458`) | **no test fails** (S7) |

Gaps: no test for duplicate delivery (S1), failed-file retry (S2), a record that no longer validates inside `_records` (S4), two creates with one id (S5),
a timeout after a successful AWS call (S6), `get` while disabled making no call (S10), suffix `.CSV` or `..csv`, a key with a space in the copy,
an `update_version` where the restore also fails. The golden file pins the ASL text, so it proves stability, not validity on AWS.

Not done by me: any real AWS check, the full suite, a browser. Everything above about ASL validity is from docs and reading, not a deploy.
