# Review: member stop when the lead is cancelled

Date 2026-12-28. Report only. No source or test file changed, no commit, no AWS call.

Verdict: correct and safe to keep. One medium finding (jobs of a stopped member are not stopped), two low ones.

## Run results

| Command | Result |
|---|---|
| `tests/agent/test_team_cancel.py` | 26 passed |
| `tests/agent/test_team_plan_critic.py` | 11 passed |
| `tests/agent/test_team_critic.py` | 30 passed |
| `tests/agent/test_team_spawn.py` | 8 passed |
| `ruff check backend/agent tests/agent` | clean |

## Findings, by severity

### M1 (medium): a member stopped by the new check does not stop its jobs

`backend/agent/loop.py:376` calls `_apply_cancel(m, m.owner)` with the default `stop_jobs=False`
(`backend/agent/service.py:1383`). Even with True it would not work: `self._expiry` is built with
`runner=None` and no orchestrator (`loop.py:269`), so `_stop_jobs` (`service.py:1348`) would write
`no_stop_path`.

Why it matters: this path runs only after the lead's own cancel failed for this member. That failure
may have come before `_stop_jobs`. The member then becomes CANCELLED here with its awaited jobs still
running. A second lead cancel skips CANCELLED members (`service.py:1339`), so the jobs are never
stopped. Paid jobs can stay up. The owner rule of 2026-12-25 says a cancelled session must not leave
paid jobs running.

Not a double-stop risk: the new path never stops jobs, so "stopped once" holds only because it is zero
for this path. Suggested fix: stop the jobs of a member before cancelling it, through the real service
(`self._expiry` lacks the orchestrator), or let `_cancel_members` also retry the job stop for a CANCELLED member that has non-terminal awaited jobs.

### L1 (low): the audit record says `stop_jobs=false` and `running_jobs=N`

Follows from M1. The record at `service.py:1417` is honest, so the gap is visible in audit, but nobody is told.

### L2 (low): missing tests

No test covers: a missing or unreadable lead record; a member with running jobs (M1); the slot and
lease release after the stop (`on_run_end` with a cancelled lead); calling the check twice; a lead
load error other than `SessionLoadError`. The author also did not revert the fix to watch the new tests
fail (the xfail-strict flip does show the old behavior failed).

## Checked and fine

- Correctness: returns False for no team, the lead, a non-RUNNING member, and a lead not CANCELLED
  (`loop.py:370-374`). FAILED and COMPLETED leads leave the member alone (tested, 2 cases).
- Lock order: the lead is loaded with `store.load` (no lock) and no member lock is held (`loop.py:372`
  before the `transaction` at `loop.py:375`). Then one member transaction, no nesting. In `step()` the
  `session` passed in is a plain load, not a held transaction (`loop.py:326`).
- Idempotent: the transaction re-checks `m.status is RUNNING` (`loop.py:376`), so a racing second
  cancel does nothing. It still returns True, which is right.
- Missing lead: `SessionLoadError` returns False, so the member keeps running. It does not crash and
  does not stop wrongly. Tradeoff: a deleted lead leaves an orphan member running until its own limits
  stop it. Other exception types from `load` would propagate to `run()` (not caught there except persist and conflict errors).
- Lease and slot: `run()` returns inside `try`, so `finally` releases the lease, then `on_run_end`
  (`team.py:1646`) releases the ledger slot with CANCELLED state. `_merge_into_lead` and `_maybe_wake`
  both return early for a cancelled lead (`team.py:1668`, `team.py:1714`). `on_run_start` is skipped, so
  the slot is not marked active first. Reasoned from code, not tested.
- Lead and non-team sessions: untouched (tested). The lead is never cancelled by this code.
- Cost: one extra `store.load` of the lead per member step, only when `team` is set and the session is a
  running member. One S3 read per step on a real store; small next to a model call. No cache.
- Tests assert real state (status, model-turn count), not mocks. The mid-run test checks no model turn.

## Not verified

- Threaded runner and real concurrent cancel versus step.
- Real S3 store, Bedrock, SageMaker, browser.
- The wider pytest suite; only the four files above plus ruff.
- Whether the lead-load cost matters at team size above 2.
