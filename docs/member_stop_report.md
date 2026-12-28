# Member stop when the lead is cancelled (B3)

Date 2026-12-28. No commit, push, deploy or AWS call. CRLF kept.

## Change

`backend/agent/loop.py`: new `AgentLoop._member_of_cancelled_lead(session_id, session=None)`.

- Returns False when teams are off, the session has no team, is the lead, is not RUNNING,
  or the lead is not CANCELLED. A FAILED or COMPLETED lead is not a cancel.
- Otherwise it loads the lead first (no member lock held), then cancels the member in its own
  transaction with the existing `AgentService._apply_cancel` (the loop already owns an
  `AgentService` as `self._expiry`). That rejects approvals, cancels pending calls, sets
  CANCELLED and writes the audit record. So `on_run_end` frees the slot as cancelled.
- Called in `run()` before `on_run_start` (the run ends, `finally` releases lease and slot)
  and in `step()` after the RUNNING check, so every model call and tool step is checked.
  A long run stops within one turn. Cost: one extra lead load per member step.
- Live lead, the lead itself and non-team sessions: unchanged.

## Tests (`tests/agent/test_team_cancel.py`)

- xfail(strict) removed from `test_a_member_left_running_after_a_failed_cancel_does_not_step`; it passes.
- New: live lead member still steps; member stops mid-run when lead CANCELLED (no model turn,
  member CANCELLED, later run does nothing); lead FAILED or COMPLETED is not a cancel (2 cases);
  non-team session and the lead itself untouched.
- `test_team_cancel.py`: 26 passed. `test_team_review.py`: 13 passed. `test_cancel_jobs.py`: 8 passed.
- `ruff check backend/agent tests/agent/test_team_cancel.py`: clean.
- One accidental run with an empty file list started a wider pytest run; it ended with no failures
  (output tail only, counts not captured).
- Not run: the other team files after the change (plan_critic, critic, spawn), because of memory.

## Not verified

- Threaded runner (tests are single-thread).
- Real AWS, real Bedrock, browser.
- A cancel landing during a model call is still handled by the existing epoch check; the member stops at the next step.
- Did not revert the fix to watch the new tests fail (the xfail was strict and now passes).
