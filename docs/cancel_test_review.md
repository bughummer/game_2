# Review: cancel tests and the three cancel fixes

Date 2026-12-28. Report-only. No source or test file was changed. No AWS calls.

Verdict: the three fixes are correct and small. No must-fix. Four should-fix or note items,
all low. The open bug B3 is low, and a small fix exists (below).

## Ran

- `tests/agent/test_team_cancel.py`: 20 passed, 1 xfailed (strict). Matches the report.
- `test_cancel_jobs`, `test_team_spawn`, `test_team_plan_critic`, `test_team_critic`, `test_team_review`: all passed (one process).
- `ruff check backend/agent tests/agent/test_team_cancel.py`: clean.

## Findings, by severity

### F1 (Low) Retry of a failed member cancel can stop jobs and audit twice
`backend/agent/service.py:1384-1415` (`_apply_cancel`), used by `_cancel_members` at :1331.
`_stop_jobs` calls the orchestrator and writes the `job_stopped` audit record inside the member
transaction, before the save. If the save then raises (the "store down" case the fix targets), the
transaction saves nothing, but the stop and the audit record already happened. The new retry in
`cancel` (:1315) runs `_apply_cancel` again on that member: second `stop()` call, second
`job_stopped` record. Stopping a stopped job is harmless, the audit gets a duplicate. The test
`test_a_second_cancel_retries...` fails `_apply_cancel` before it does any work, so it cannot see this.
Fix if wanted: none needed now. Note it in the audit docs, or make `_stop_jobs` skip jobs it
already stopped.

### F2 (Low) A cancelled lead drops the worker's experiment ids
`backend/agent/team.py:1672-1674`. The early return in `_merge_into_lead` also skips the
`worker` branch that copies `member.experiment_ids` into the lead. For a cancelled lead that is
intended, but experiments made by a worker that completed after the cancel are no longer linked to
the lead session. Not tested. Probably acceptable; say so in the README.

### F3 (Low) Orphan CANCELLED members and a stray ledger after a refused spawn
`backend/agent/team.py:928-936`, `:959-964`, `:812-815`, `:1106`, `:1189`.
When `_attach` raises, the members were already written by `store.create`. `_discard` marks them
CANCELLED, but they are not in `lead.team.children`, so no lane or view shows them. They remain as
cancelled sessions in the store, with `lead_id` set. Whether the session list shows them was not
checked. `ledger_for_new` also leaves a ledger for the lead in `_ledgers`. No slot is taken
(`request_slot` comes after `_attach`), so no slot leaks. No approval leaks (new members have none).
No lock leaks: `_attach` uses one `with` transaction, and `ConflictError` leaves it without saving.
If the orphans matter, create the children after `_attach` is known to pass, or delete them.

### F4 (Low) Test gaps
`tests/agent/test_team_cancel.py`
- :587 (`test_cancel_twice_is_idempotent`): the lead has no job, so a second stop of a lead job
  is not asserted. Code reading says it cannot happen (the lead branch returns before `_apply_cancel`), so it is fine.
  Also no count of audit records.
- :283-300: the last assert uses `lead.transcript[-1:]`, which is nearly empty. It proves little.
- :482 `parametrize("tool", ["start_workers"])` has one value. `start_critic` and the plan critic
  spawn (`team.py:812`, `:1189`) have no test, only the shared `_attach` path covers them.
- Not tested: a spawn refused by `_attach` leaves no ledger slot and no RUNNING member for the
  plan critic path, where `_discard` is followed by a second lead transaction (:828).

## Checks asked for

| Check | Result |
|---|---|
| `cancel` second call (service.py:1315) correct, minimal | Yes. Lead is not re-cancelled, `_cancel_members` skips finished members, so jobs are stopped once. No new revision (test :587). Member cancelled alone: `_cancel_members` returns at once (:1333). |
| Second cancel re-stops jobs or double-audits | Not in normal cases. Only after a raised member save (F1). |
| `_attach` ConflictError discards new members, no RUNNING orphan | Yes. Members become CANCELLED, never kicked, no slot. Orphan CANCELLED records stay (F3). |
| Race, cancel vs spawn | Safe. `cancel` sets CANCELLED in the lead transaction first, then reads children. A spawn either attaches first (cancel sees the child) or hits the check (refused). Both take the lead lock. |
| `_merge_into_lead` loses a legit result for a live lead | No. The check is `status is CANCELLED` only, under the lead lock. A cancelled single worker on a live lead still merges (test :372). |
| Reviewer/critic state stuck | For a cancelled lead it stays `none` or `running`, but the lead is final, so nothing reads it. `_maybe_wake` already returns for CANCELLED (team.py:1745). The view may show `running` review_state on a cancelled lead; not checked in the page. |
| Deadlock or lock order | None found. `cancel` never nests locks: lead transaction ends before `_cancel_members`, then one child lock at a time. `_attach` and `_merge_into_lead` hold only the lead lock. `_discard` runs after `_attach` released it. |
| Fixes are minimal | Yes: 3 changes, about 8 lines. |
| Tests fail without each fix (from code) | B2 :431: yes, old early return leaves the member RUNNING. B4 :488/:504: yes, members would attach and stay RUNNING. B1 :302/:314: yes, verdicts/critique would merge, `deliver_critique` would add an entry. The report says they failed before; consistent with code. I did not revert the fixes to run them. |

## B3 (member left RUNNING after a failed cancel still steps)

Severity: Low, agreed. It needs a store failure on one member at cancel time, and a second
cancel (the owner clicking again) fixes it. The cost is model turns and possibly a paid call on
that member. Costly calls need an approval card, and the lead's cancel (`_apply_cancel`) is
the thing that failed, so a pending card would stay open. Also, the view hides it (the lane shows
`running`; test :414).

Smallest safe fix (not implemented): in `AgentLoop.step` (`backend/agent/loop.py:321`), after the
terminal check at :331, for a session with `team.role != "lead"` load the lead and return
`StepOutcome.DONE` when the lead is CANCELLED. About 6 lines, one extra store load per member
step. Better still, do it once in `run()` before the lease, plus once before each model call
(`_decide_next`), so a long member run stops within one turn. Risks: the member stays RUNNING in
the store, so also set it CANCELLED in a transaction there, or `on_run_end` will release its
slot as running. The xfail test would then pass, and `strict=True` will force removing the marker.
A second option: surface it in the view (lane `error`) so the owner sees it. That is not a stop.

## Not verified

- Did not revert each fix to watch the tests fail (reasoned from code only).
- No threaded runner run; races are simulated on one thread.
- Whether the session list or UI shows the orphan members (F3).
- Page, SSE, real Bedrock, real SageMaker stop.
- `start_critic` spawn after cancel, plan critic spawn after cancel (no test).
- Full suite not run (memory); only the files listed above.
