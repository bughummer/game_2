# Review of the two fix rounds

Reviewer: independent, report only. No source file changed. Tests run: test_team_review_fixes, test_team_critic, test_team_budget, test_team_misc, test_agent_routes, test_live_loop, test_web_ui_assets, test_team_spawn: all passed. `ruff check .`: clean. Not run: full suite, browser, real SSE, AWS. Failing-first was reasoned from the reports, not re-run.

## Verdicts

Round A (docs/review_fixes_report.md)

| Fix | Verdict | Where / why |
|---|---|---|
| 1 wake-up race | ok, one edge | team.py:1447 `_maybe_wake` takes the lead transaction and acts only if the lead is `waiting_for_job`. A member's wake blocks on the lead lock, then sees the saved status. Two members ending together: the second sees a changed status and returns. `_kick` runs after the `with`, so no lock is held while waking. Ledger lock is a leaf. No deadlock or double wake found. Edge: S-1. Unverified: that every `_team_final_hold` call (loop.py:1473) runs inside the lead's transaction. |
| 2 raised limit | ok, one gap | service.py:1198-1264. Lead transaction ends, then `set_limits`, then one member transaction at a time. No nested locks. Gap: S-2. |
| 4 reviewer tools | ok | team.py `allows`: role reviewer gets only `REVIEWER_TOOLS`. |
| 5 supported needs own evidence | ok | tools_team.py:215-240 checks the id against that claim's own `call_ids` and against calls the reviewer read. |
| 6 LiveBus last_id | ok | live.py:88 `_floors` restores the id when a ring is re-made. Limit: N-1. |
| 7 atomic SSE slot | partly | routes/agent.py:200 checks and takes the slot in one step. The 204 and 429 paths take none. Release once via `SseFrames.close` (live.py:190). Risk: S-3. |
| 9 flush_dirty | ok | team.py:516, loop.py:560. A crash before the flush loses no reservation: `reserve` mirrors costly and spend into the member's counters (team.py:512), saved in the same transaction, and `_restore` raises the ledger to the max over members. Only `costly_keys` (duplicate guard) can be lost. A failed save drops the dirty flag: N-2. |
| 10 review_state failed | ok | team.py:1437 sets it; assistant.js:1006 shows a text for it. |
| 11 unverified mark | ok | team.py:1037, view.py:329, assistant.js:1018. |
| 12 team spend | ok | team.py:547 reads `ledger.spend`. |
| 13 204 when finished | ok | routes/agent.py:196. JS closes on any `onerror` (assistant.js:396) and keeps polling: N-4. |

Round B (docs/critic_fixes_report.md)

| Fix | Verdict | Where / why |
|---|---|---|
| S1 failed vs declined | ok | Page text at assistant.js:934. `_declined` in team.py not re-read: unverified. |
| S2 empty baseline | ok | critic.py:127-131. `{}` gives None. Dict of empty values: N-3. |
| S3 holdout vs validation | ok on shape, one gap | critic.py:157-175 matches `holdout_summary` (views.py:133, `status`) and `validation()` (validation.py: "completed" only with a report, `report` dump). Gap: S-4. |
| S4 contract-built tests | partly | Report admits `start_training` and the live leakage tool shape are not covered. See S-5. |
| S5 no lead numbers to critic | ok | Packet holds a count. Unverified that no other packet field carries lead numbers. |
| N1 re-check in lead lock | ok | team.py `spawn_critic` raises ConflictError inside the transaction. |
| N2 panel cache | ok | assistant.js `delete S.keys.critic`. Parsed by esprima per the report, not run in a browser. |
| N3 latest comparison | ok | critic.py:285 `_keep_latest_comparison`. Ties or a missing `finished_at`: unverified. |
| N4 failed-spawn cleanup | ok | Child removed from `children`. The child session may stay in S3: unverified. |
| N5 default-on flow | ok | test_team_spawn default-on test passes. |

## Findings

Must-fix: none found.

Should-fix
- S-1 team.py:1447. `waiting_for_job` also means "lead waits for a SageMaker job". A worker ending then turns that wait into "team settled" (waiting_for_user, or auto wake) while the job still runs. Fix: skip in `_maybe_wake` when the lead has an undelivered awaited job, or give the team wait its own marker. Unverified: whether the job watcher later resumes the lead anyway.
- S-2 routes/agent.py:276, service.py:1198. `continue_after_limit` has no `agent_id`, so a member stopped by a team cap cannot be raised from its own lane. Fix: accept `agent_id`, or raise on the lead and resume the member. Unverified: whether the lead always shows the team-cap stop.
- S-3 live.py:190-200. `close()` sets `_open=False`, then `_frames.close()`. If that raises (generator still running in a pool thread after a disconnect), `release_client` never runs and the slot leaks. Fix: `try: self._frames.close()` / `finally: self._bus.release_client()`, plus a test that closes while a thread is inside `next`.
- S-4 critic.py:165-175. `labels_present` comes from `report`, but `get_validation` is a verbatim view. If the view trims `report`, the value is None and may read as "no labels". Fix: treat None as unknown; test with a trimmed view. Unverified: the view's trim rules.
- S-5 critic.py `_leak_findings`. The live `get_leakage_findings` has no `checks_executed/skipped`, so a real run can read "0 checks". Fix: read the fields the tool returns and test from its real output.

Nit
- N-1 live.py `_drop_idle`: after the floor cap or a restart, ids restart at 0, so a client with a higher `Last-Event-ID` waits for ids that never come. Add a `shortcut:` comment.
- N-2 team.py:516-520. Clear `dirty` only after `_persist` succeeds. Safe today because of the counter mirror.
- N-3 critic.py:127. Treat a baseline dict with only empty values as no evidence.
- N-4 assistant.js:396. Close the stream only when `es.readyState === EventSource.CLOSED`; a network blip now ends streaming for the session.

## Not checked
Real multi-agent runs, browser behavior, `deliver_critique` locking inside the lead transaction, `SseFrames.__del__` under Starlette on disconnect.
