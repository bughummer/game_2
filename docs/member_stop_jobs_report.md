# Member stop: jobs are stopped (review finding M1)

## Change
Option (a). The loop's private `AgentService` (`loop._expiry`) now gets the orchestrator from
`services.orchestrator`, the same object `wiring.py` gives the real service. The loop check
`_member_of_cancelled_lead` calls `_apply_cancel(m, m.owner, stop_jobs=True)`.

Why (a), not (b): it is two lines, it stops the jobs at the moment the member is cancelled, and
it needs no change to `_cancel_members`. Option (b) would leave jobs running until the owner
cancels the lead again.

Behaviour:
- Stop runs inside the member's own transaction (no nested lock), as before.
- A failing or missing stop path is caught in `_stop_jobs`: one `job_stopped` audit record with
  `result=failure` and a reason; the member is still cancelled; the loop does not crash.
- No double stop: the check runs only for a RUNNING member, and `_cancel_members` skips
  CANCELLED members. A second lead cancel does nothing for it. No `_stop_jobs` change was needed.
- If `services` has no orchestrator (a test or setup without one), the audit says `no_stop_path`.

## Files
- `backend/agent/loop.py`: orchestrator passed to `_expiry`; `stop_jobs=True` in the check.
- `tests/agent/test_team_cancel.py`: 3 new tests (+ import of `SessionLoadError`).

## Tests
- test_team_cancel.py: 29 passed (26 before + 3 new, as counted by the run).
- test_cancel_jobs.py: 8 passed. test_team_spawn.py: 8 passed. test_team_review.py: 13 passed.
- `ruff check backend tests/agent/test_team_cancel.py`: clean.
- With `stop_jobs=True` reverted, 2 of the 3 new tests fail (stop once; failed stop audited).
- New tests: member job stopped once, slot freed (ledger `done`, lease None), second lead cancel
  does not stop or audit again; failed stop audited, member still CANCELLED, no raise; lead
  record missing keeps the member RUNNING, no crash, no stop.

## Not verified
- Real orchestrator / SageMaker (fake orchestrator only). Real Bedrock, threaded runner, browser.
- Wiring was read, not run: `services.orchestrator` is the same attribute used for the service.
- Not covered: a member whose own cancel fails inside `_apply_cancel` before the stop (the
  member still keeps running until the loop check cancels it, which now stops jobs).
- CRLF kept in the edited files. Nothing committed. `loop.py` also holds earlier uncommitted work.
