# Review: member job-stop fix

Verdict: correct. No must-fix. Four low findings.

## Findings (by severity)

1. LOW - a failed stop is never retried. `backend/agent/loop.py:386` cancels the member even when `stop` raised (`service.py:1360-1373` only audits `failure`). The member is then CANCELLED, and `_cancel_members` skips it (`service.py:1339-1343`). So a job whose stop failed runs until its time limit. This is the same as the normal cancel path, and it is audited. Not a regression.
2. LOW - an exception other than `SessionLoadError` from `_apply_cancel` is not caught at `loop.py:386`. `run` only catches `SessionPersistError` and `SessionConflict` (`loop.py:314-317`), so it would reach the runner. The member stays RUNNING, the lease is released and the slot freed (`finally`). The next run retries. `_stop_jobs`, `_discard` and `_write_audit` swallow their own errors, so this needs a bug elsewhere.
3. LOW - tests do not prove the wiring. `_member_with_job` sets `expiry._orchestrator` by hand (`test_team_cancel.py:~735`). Deleting `orchestrator=` at `loop.py:279` leaves all 3 tests green.
4. LOW - test 3 (missing lead) calls `_member_of_cancelled_lead` directly, not `run`. It passes with or without the fix. It guards old behaviour only.

## Checks you asked for

- Same orchestrator in production: yes, by reading. `wiring.py:154` and the loop (`services=services`, `wiring.py` build call) get the same `services` object. `loop.py:279` reads `getattr(services, "orchestrator", None)`, and `wiring.py:154` reads the same attribute. Same instance, not None when set. If `services` has none, `_stop_jobs` audits `no_stop_path` (`service.py:1350,1356`) and does not crash.
- Scope: `_stop_jobs` loops over `s.awaited_jobs` of the member being cancelled (`service.py:1352`), skips terminal jobs, and calls `stop(execution_id)` for each. It never touches the lead or other sessions. `SageMakerOrchestrator.stop` (`orchestration/sagemaker.py:552`) acts only on that execution, and returns early if it is not RUNNING, so a repeat is harmless. Whether a member's `awaited_jobs` can hold an execution that belongs to the lead: not verified.
- A stop that raises: caught per job (`service.py:1366`), audited as `failure`, status still set to CANCELLED (`service.py:1425`). It cannot crash the loop.
- Double stop or audit: the check runs only for a RUNNING member (`loop.py:376,385`). `_cancel_members` skips CANCELLED members. Test 1 covers it.
- Locks: the lead is loaded with no lock held (`loop.py:378`). Then one transaction on the member only (`loop.py:384`). Callers at `loop.py:306` and `loop.py:342` hold no transaction. No nesting. The stop call (network) runs while the member lock is held, as in `cancel` via `_owned`.
- Would tests fail without the fix: tests 1 and 2 yes (reason from code). With `stop_jobs=False`, `_stop_jobs` never runs, so no `job_stopped` audit and `orchestrator.stopped` stays empty. I did not revert the code to confirm.

## Runs (one at a time)

- test_team_cancel.py: 29 passed
- test_cancel_jobs.py: 8 passed
- test_team_critic.py: 30 passed
- test_team_plan_critic.py: 11 passed
- `ruff check backend tests/agent/test_team_cancel.py`: All checks passed

## Not verified

Real SageMaker or Bedrock, threaded runner, browser. Fix reverted to see tests fail (reasoned only). Whether `awaited_jobs` can hold foreign executions. Other test files and the full suite. The `services` object at the real server start (read, not run).