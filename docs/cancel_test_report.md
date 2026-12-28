# Cancel of a live team: test report

Date 2026-12-28. Question: can anything keep running, loop or merge after the owner cancels?
Answer: five real leaks were found and fixed with three small source changes. One leak
remains by design (a member whose cancel raised keeps stepping until a second cancel).

All tests are offline. File: `tests/agent/test_team_cancel.py` (20 passed, 1 xfailed strict).
Method: `QueueRunner` records kicks and runs them only when the test says so, so a member can
be "running" at the moment of the cancel. A pump limit of 60 runs fails a runaway kick chain.
A scripted fake raises when asked for a step it was not given, so any model turn after a
cancel is counted (`_turns`).

## Scenarios

| # | Scenario | Result | Evidence (`tests/agent/test_team_cancel.py`) |
|---|---|---|---|
| 1a | Cancel lead, 3 workers (2 active, 1 queued), jobs on lead, worker, queued worker | Pass. All CANCELLED, 3 jobs stopped, no kick, no model turn after, even when each member is run late | :225 |
| 1b | Worker waiting on a costly card | Pass. Approval REJECTED, pending call CANCELLED, no turn | :255 |
| 2a | Reviewer running | Pass. No step, no verdicts merged | :283 |
| 2b | Reviewer verdict lands after cancel | Fixed (was a leak, see B1) | :302 |
| 2c | Critique lands after cancel | Fixed (was a leak, see B1) | :314 |
| 2d | Critic running | Pass. No step, no critique | :329 |
| 2e | Plan critic running, start_workers call open | Pass. No worker started, nothing merged, call CANCELLED | :342 |
| 3 | Cancel one worker (not lead) | Pass, see "Actual behavior" | :372 |
| 4a | Member cancel raises | Pass as documentation: lead CANCELLED, member stays RUNNING, only a log line | :414 |
| 4b | Second cancel retries that member | Fixed (was a leak, see B2) | :431 |
| 4c | Member left running after failed cancel does not step | xfail strict (B3) | :449 |
| 5a | Call executing at cancel | Pass. Its result lands (SUCCEEDED), queued call CANCELLED, 1 lead turn total | :464 |
| 5b | `start_workers` spawns after cancel | Fixed (was a leak, see B4) | :488 |
| 5c | `start_review` spawns after cancel | Fixed (same fix, B4) | :504 |
| 6a | auto_wake=True, members end after cancel | Pass. Lead never kicked, never resumed | :528 |
| 6b | auto_wake already set lead RUNNING and kicked, then cancel | Pass. Kicked run does nothing | :544 |
| 6c | Job finishes after cancel (watcher sweep) | Pass. Lead untouched, watcher drops it, no kick | :557 |
| 7a | Cancel twice | Pass. Jobs stopped once, no new revision, no kick | :581 |
| 7b | Cancel with worker card pending | Pass. Card REJECTED, no team, decide gives Conflict | :600 |
| 7c | Cancel with plan-critic hold card pending | Pass. No worker, card dead | :620 |
| 8 | Steer, resume, continue, decide after cancel (lead and member) | Pass. All refused with Conflict, no kick, no write | :652 |

## Actual behavior worth knowing

- Cancel of one worker: the worker ends CANCELLED. The lead stays alive. When the last
  other member stops, the lead parks as `waiting_for_user` with the line "Team members
  stopped: A cancelled, B completed". The owner can resume it. The cancelled worker cannot be
  resumed. The lead cannot start a second team (`team_exists`), because a cancelled worker
  still counts as a member. So the 2 to 3 worker limit cannot be passed. The next card is
  `start_review`, not `start_workers`.
- A queued member that was cancelled is still kicked when a slot frees up. Its run ends at
  once with no model turn (the loop sees a terminal status). Harmless, one wasted lease.
- A cancel while a call is executing does not stop that call. Its result is recorded, then the
  loop stops. A paid call that already started keeps running (jobs are stopped by `stop_jobs`).

## Bugs

| ID | Severity | Bug | Status |
|---|---|---|---|
| B1 | Medium | A reviewer, critic or plan critic that finished after the cancel merged its result into the cancelled lead (verdicts, critique, `review_state`), and `deliver_critique` added a transcript entry to it. Failed before the fix: tests :302 and :314 | Fixed |
| B2 | Medium | A member whose cancel raised stayed RUNNING, and cancelling the lead again returned early without retrying it. Nothing but a cancel on the member id fixed it. Failed before the fix: :431 | Fixed |
| B4 | High | Cancel arriving while `start_workers`, `start_review`, `start_critic` or `start_plan_critic` was executing: the spawn did not check the lead. The new members were created, attached to the CANCELLED lead and kicked, so they ran model turns (and could start paid steps) for a cancelled lead. Failed before the fix: :488 and :504 | Fixed |
| B3 | Low | A member left RUNNING by a failed cancel still takes model turns: the loop never checks the lead's status. The failure is only logged (`Team member ... could not be cancelled`) and the returned view shows the lane as running with no error. Needs a loop check or a view field (more than 15 lines). | Open, xfail strict :449 |

Before the fixes the file had 6 failures (the five tests above plus one test bug I corrected).

## Source changes (3, all small)

All three files use CRLF, kept.

1. `backend/agent/service.py:1315` `AgentService.cancel`. A repeated cancel of an already
   cancelled session now calls `_cancel_members` and returns the fresh view, instead of
   returning at once. `_cancel_members` skips finished members, so it stays idempotent (B2).
2. `backend/agent/team.py:964` `_attach`. Inside the lead transaction it raises
   `ConflictError(session_cancelled)` when the lead is CANCELLED. All four spawn paths call
   `_attach` inside a `try` that discards the new members (marks them CANCELLED) and re-raises,
   so the tool call fails and nothing runs (B4). `team.py` is untracked in git, so there is no
   diff for it.
3. `backend/agent/team.py:1672` `_merge_into_lead`. Returns when the lead is CANCELLED (B1).

Nothing else was touched. `tests/fixtures/pre_agent_surface.json` was not edited.

## Tests run

- `tests/agent/test_team_cancel.py`: 20 passed, 1 xfailed (strict).
- Other team and cancel files in one run: `test_team_approvals`, `test_team_budget`,
  `test_team_critic`, `test_team_misc`, `test_team_plan_critic`, `test_team_review`,
  `test_team_review_fixes`, `test_team_role_models`, `test_team_routes`, `test_team_spawn`,
  `test_cancel_jobs`, `test_fix_rounds_fixes`: 137 passed.
- `ruff check .`: all checks passed. `ruff format` run on the new test file only.
- Run one process at a time. No full suite.

## Not verified

- Real Bedrock and SageMaker (a real stop of a running training job, real in-flight model call).
- The threaded runner (`ThreadAgentRunner`): races were simulated by running the cancel at the
  start of a handler, on one thread. Real timing windows (cancel between `_cancel_members`
  loading the children and a spawn attaching one) are covered by the transaction check in
  `_attach`, but not run with threads.
- The page (cancel button, lanes) in a browser, and the SSE stream after a cancel.
- Crash recovery of a cancelled team after a restart.
- Cancel of `start_critic` spawn (same `_attach` path as the tested reviewer spawn).
