# Fix rounds: fixes report

Source: `docs/fix_rounds_review.md`. Nothing committed or pushed. `pre_agent_surface.json` and the MCP tool list were not touched.

| Finding | Fixed | Change | Test (`tests/agent/test_fix_rounds_fixes.py` unless noted) |
|---|---|---|---|
| S-1 | yes | `team.py _maybe_wake`: returns when the lead has an awaited job in `running` or `unknown`. The job watcher resumes the lead, which re-checks the team. | `test_a_worker_ending_does_not_settle_a_wait_for_a_real_job`; `..._waiting_on_the_team_is_still_settled...`; `..._waiting_on_both_settles_only_once_the_job_has_ended` |
| S-2 | yes | `continue_after_limit(..., agent_id=None)` in service and route. `_agent_target` checks lead, member and owner. The raise goes to the member, then to the lead, then `_share_limits` copies it to the ledger and members. Only the target is resumed. | `test_a_member_stopped_at_a_limit_can_be_raised_and_resumed_by_agent_id`; `test_continue_after_limit_with_a_wrong_agent_or_owner_is_refused` |
| S-3 | yes | `live.py SseFrames.close`: `try/finally`, slot released once. | `test_the_sse_slot_is_given_back_once_even_if_the_generator_close_raises` |
| S-4 | yes | `critic.py _validation`: `validation_labels_present` is set only when it is a bool. Unknown is left out. | `test_validation_labels_present_none_is_unknown_not_no_labels` |
| S-5 | yes | `_leak_findings` reads `findings` and `feature_risks` (the real keys of `get_leakage_findings`). `checks_reported` is False when the tool gives no check list: "no evidence" for that part. Tool output unchanged. | `test_leakage_facts_read_the_fields_the_real_tool_returns`; two older tests in `test_team_critic.py` updated to the new facts |
| N-1 | yes | `shortcut:` comment in `LiveBus._drop_idle`. No code change. | none needed |
| N-2 | yes | `_persist` returns bool; `flush_dirty` clears `dirty` before the write and sets it again if the write fails. | `test_the_ledger_stays_dirty_when_the_save_fails_and_is_cleared_when_it_works` |
| N-3 | yes | `_free_form_baseline`: a dict with only empty values (None, "", [], {}) is no evidence. `0` still counts. | `test_a_baseline_of_only_empty_values_is_no_evidence` |
| N-4 | yes | `assistant.js onerror`: `es.readyState === EventSource.CLOSED`. | `test_web_ui_assets.py::test_page_marks_unverified_claim_numbers_failed_reviews_and_204` (needle changed); `assistant.js` parses with esprima |

## Failing first
Each fix was reverted alone, and its test failed (S-1 two tests, S-2 success test, S-3, S-4, S-5, N-2, N-3). Files were restored after each run. N-4's check is a text needle, shown failing only by the old text not matching.

## Tests run
- `tests/agent/test_fix_rounds_fixes.py`: 10 passed.
- Targeted run (fix_rounds_fixes, team_critic, team_review_fixes, team_budget, team_misc, team_spawn, team_routes, web_ui_assets, live_loop, agent_routes, team_approvals, team_review): all passed.
- `test_service.py`, `test_loop_gating.py`: passed.
- `ruff check .`: clean. `ruff format --check` on the files I touched: clean (24 other files in the repo were already unformatted; not touched).
- `scripts/inherited_manifest.py --write` run; no inherited file changed by me.
- Full suite not run (memory).

## Unverified / limits
- The lane page has no "raise limit" button for a member. Only route and service accept `agent_id`; `assistant.js` still sends the lead's call.
- S-1: whether the job watcher resumes a lead that waited on a job and a team at once was not run end to end. The test covers the wake check only.
- S-2: a raise from a member lane also raises the lead's limit by the same amount (the team cap is the lead's limit).
- Browser behavior of N-4 and live SSE not observed. Real Bedrock/SageMaker not run.