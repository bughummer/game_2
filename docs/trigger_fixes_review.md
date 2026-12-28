# Review of the trigger fix round (`docs/trigger_fixes_report.md`)

Reviewer: an independent worker (did not write the fixes). Date 2026-12-28. Read-only: no source,
test, fixture or existing doc was changed. No AWS call, no commit.

**Verdict: not safe to enable triggers yet.** M1 is fixed: no key, bucket or etag can change the
shape of the machine's input, and no S3 call takes its bucket from the input. What blocks enabling
is outside M1: (1) `files_per_day` and `max_concurrent` are still not enforced, so a burst of
uploads starts one SageMaker job per file with no cap (spend); (2) no IAM file exists for the
machine or events role; (3) the behaviours that decide whether any trigger works at all (the
JSONata `CopyInput` state, the `Status Code: 404/412` cause text, the `InputPath` delivery) are
checked only by text, and need one smoke run in the account. One should-fix on the guard (S-1,
dot segments in the key) should go in before the smoke run.

## Findings

### Must-fix before triggers are enabled

- **MF-1 Caps not enforced (open item, honestly labelled).** `backend/services/triggers.py:424`
  stores `files_per_day` / `max_concurrent`, nothing in the machine or service reads them. The
  report itself says "do not switch triggers on in a shared setup" (section 4). This is an owner
  decision, but it is a gate for enabling, not a later nicety.
- **MF-2 No smoke run of the machine in AWS.** Items G (`CopyInput`, `trigger_machine.py:344`),
  A (`ClaimError`, `trigger_machine.py:273`) and M1's `InputPath` delivery are unproven. AWS docs
  do allow a JSONata state inside a JSONPath machine
  ([state machine structure](https://docs.aws.amazon.com/step-functions/latest/dg/statemachine-structure.html)),
  which lowers the G risk, but the exact error names and cause text are not documented
  guarantees. If the 404 text differs, every file fails closed at the claim.
- **MF-3 No IAM file** (item N, text only). The machine needs `s3:DeleteObject` on `seen/`,
  `events:PutEvents`, `s3:ListBucket`; the control plane needs `states:ListStateMachines`.
  Without them every run fails closed (safe, but nothing works).

### Should-fix

- **S-1 Dot segments pass the guard.** `trigger_machine.py:156` builds the pattern
  `ml-factory/triggers/<id>/incoming/*<suffix>`; `*` spans `/`. My probe (scratch script, see
  below) sent `incoming/../../../pipelines/owner/churn/v1/snapshot/model.csv` and it reached
  `ClaimHead`; `incoming/./a.csv` and `incoming/..%2F..%2Fx.csv` too. S3 keys are literal and the
  object must really exist under `incoming/` (S3 sends the event), so this is only a cross-prefix
  read if Step Functions' SDK or S3 normalises `..` in `Key` / `x-amz-copy-source`. I could not
  confirm either way offline. The bucket is fixed, so the worst case stays inside the artifact
  bucket (another owner's artifact copied into this trigger's `runs/` and scored). Cheap close:
  add `Not StringMatches "*/../*"` and `"*/./*"` (and a leading `../`) to `Guard`, plus a test.
- **S-2 The walker short-circuits `And`.** `tests/backend/test_trigger_fixes.py:71` stops at the
  first false item. If Step Functions evaluates a missing `Variable` inside `And` as a runtime
  error, a malformed event fails with `States.Runtime` instead of `NotForThisTrigger`. Still fails
  closed and before any S3 call, so only the error name in a smoke test would differ.
- **S-3 "Job name in use" ends as success.** `trigger_machine.py:426`. If an operator deletes
  `seen/<hash>` to retry a file whose job failed (the manual retry the report implies for item C),
  the new run ends `AlreadySeen` (Succeed) with no `failed/` marker. The retry silently does
  nothing. Document it next to item C or include the claim time in the job name.

### Nits

- `triggers.py:282` `_find_machine_arn` in `delete` runs outside the `try`, so a denied
  `ListStateMachines` escapes as a raw client error, not `UpstreamError`.
- `triggers.py:436` builds `output_prefix` (`.../results/`) in the service, not in
  `ml_engine/io/layout.py`. Likely older than this round (layout.py was not touched); the field is
  unused (base S8).
- A `ClaimPut` that times out after it took effect keeps the claim (no release on that path). The
  report's "a failure of the claim keeps the claim" covers it; just noting the stuck-file case.
- `Score` keeps the claim on any error, including a `ValidationException` where no job ran. The
  label "the job ran and failed" is slightly narrower than the code.
- An empty etag (`""`) passes `Guard` (`IsString` only). Harmless: `CopySourceIfMatch ""` fails
  the copy and releases the claim.
- `.CSV` vs `.csv`: rule and guard are both case-sensitive, so the behaviour is consistent; an
  upper-case suffix is just ignored (labelled not fixed, honest).

## M1: can input change the machine's shape or reach outside the prefix?

| Input | Tried | Result |
|---|---|---|
| key with `"`, `\`, JSON text, `'{}`, newline | the author's 7 keys (pass) | shape stays `bucket,key,etag,hash,claim` |
| key with `../`, `./`, `%2F` | my probe | passes `Guard` (S-1) |
| extra fields in `detail` (`hash`, `bucket.extra`) | my probe | dropped by `Prepare`; shape unchanged |
| bucket | another bucket refused (author); I removed the bucket check in a copy and the test failed | every S3 state uses `self.bucket` (read in code: `CheckSize`, `CopyInput`, `s3()`) |
| etag `""`, 5000 chars, `e"}{` | my probe | reaches `ClaimHead`; values only go to hash, claim body, `CopySourceIfMatch` |
| trigger id, prefix, suffix | `_match_literal` escapes `*` and `\`; id limited to `[a-z0-9-]` | no injection path found |
| hash collision via `\|` in key | read | only the key can hold `\|` and it is the second field; etag and version id cannot, so the joined string is unambiguous |
| CopySource | text only | bucket is a JSON literal of `self.bucket`; key goes through `$encodeUrlComponent` per segment |

Conclusion: no input reshapes the machine input or changes the bucket. Reaching outside
`incoming/` within the bucket depends on dot-segment handling (S-1), unverified.

## Each reviewed fix

| Item | Report label | My view | Evidence |
|---|---|---|---|
| M1 template removed, `InputPath $.detail` | fixed | correct | code read; author tests pass |
| M1 `Guard` | fixed | correct, gap S-1 | probe; revert of bucket check fails a test |
| M1 fixed bucket in S3 calls | fixed | correct | revert of `CheckSize` bucket fails a test |
| M1/N7 optional version id | fixed | correct | read |
| A claim fails closed | fixed | correct in code, cause text unverified | revert of status check fails a test |
| B job name in use | fixed | correct, see S-3 | revert fails a test |
| C claim release | partly fixed | honest | read; release on `CheckSize`, `PutRejected`, `CopyInput`, `PutRequest` |
| D unreadable record | fixed | correct | read `_load`, `_records`, `get` |
| E delimiter listing | fixed | correct | read |
| F gate only spend | fixed | correct | read |
| G CopySource encoding | fixed in document | unverified | text only |
| H undo before call | fixed | correct | read |
| I names in use | fixed | correct | read |
| J concurrent creates | not fixed | honest | `shortcut:` note present |
| K image | fixed | correct | read |
| L formats | fixed | correct | read |
| M SSE | fixed | correct | read: `s3(write=True)` and `CopyInput` |
| N IAM | text only | honest; MF-3 | no IAM file |
| O FailedEntryCount | fixed | correct | revert of `_remove_target` check fails a test |
| reconcile per trigger, target settings | fixed | correct | read |
| reconcile machine definition | not fixed | honest | |

## Text-only checks: what they would miss

- `CopyInput`: a JSONata syntax error, a wrong `$states.errorOutput` shape, `Output` vs
  `ResultPath` rules, or AWS refusing the state at `CreateStateMachine` (then no trigger can be
  created). The test helper only joins string literals.
- `ClaimError`: the real `Cause` text of a 404 / 412 from the SDK integration.
- Golden file `tests/fixtures/trigger_machine_golden.json`: regenerated from the generator in this
  round, so it pins today's output and catches change, not correctness.
- The walker is the author's reading of Choice/Pass (see S-2).

## Claims in the report vs tool output

- Test counts: my run of the five trigger and manifest files passed (exit 0, 217 tests =
  79+12+59+63+4). The boundary, scoring and pipeline files passed (exit 0).
- "32 of 32 reverts fail": the script was not kept, so not checkable. I reverted 5 fixes myself
  in a scratch copy outside the repo; all 5 made a named test fail.
- "layout.py and pipeline.py unchanged this round": their write times (12:04 and 12:19 local) are
  before the fix files (14:49 local). Consistent.
- `ruff check .`: "All checks passed!" (confirmed).

## Platform rules

- New paths only in layout.py: the machine takes every path from `TriggerLayout`; the
  `output_prefix` nit above is the one literal.
- Env reads: none in `triggers.py` or `trigger_machine.py` (grep for `os.environ` / `getenv`).
- No prices in the two files (grep). `boto3` is not imported; the image resolver imports lazily.
- `tests/inherited_manifest.json` not touched; `tests/test_inherited_manifest.py` passes.

## What I ran

| Run | Result |
|---|---|
| pytest `test_trigger_fixes.py`, `test_trigger_machine.py`, `test_trigger_service.py`, `test_trigger_slice1.py`, `tests/test_inherited_manifest.py` (one process) | exit 0, all passed |
| pytest `tests/test_architecture_boundaries.py`, `test_scoring_job_spec.py`, `test_pipelines.py` (one process) | exit 0, all passed |
| `ruff check .` | All checks passed |
| probe script (outside repo): guard with untested keys, etags, extra fields | results above |
| 5 single reverts in a scratch copy outside the repo (guard bucket check, `CheckSize` bucket, `ClaimError` status, `ResourceInUse` catch, `_remove_target` count) | 5 of 5 failed a test |

## What I did not run

The full suite, anything on AWS, the JSONata expressions, the other 27 reverts, and a check of
whether S3 or the Step Functions SDK normalises `..` (S-1).
