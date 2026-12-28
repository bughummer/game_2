# Review fixes report

Findings are from `docs/code_review.md`. Nothing was committed or pushed. `pre_agent_surface.json` (its +1 line predates this work) and the MCP list were not touched. New and edited files are CRLF.

## (a) Findings

| # | Finding | Result | Test |
|---|---|---|---|
| 1 | Lost lead wake-up | Fixed. `_maybe_wake` now always checks the lead's status under the lead lock (it only skips a finished lead). A lead still deciding to wait holds that lock until it has saved `waiting_for_job`, so a member that stopped without taking the lock (failed or cancelled) can no longer be missed. | `test_team_review_fixes.py::test_a_worker_failing_while_the_lead_decides_to_wait_still_wakes_the_lead` (written first; it failed with `waiting_for_job` before the fix, passes after; it races a real thread against the lead's decision) |
| 2 | Limit raise did not reach the team | Fixed. `continue_after_limit` now calls `_share_limits`: `TeamLedger.set_limits` and each member's own limits (one transaction at a time, after the lead's). Members already stopped at a limit stay stopped: resume them with `agent_id`. | `test_raising_a_limit_on_the_lead_reaches_the_ledger_and_the_members` |
| 3 | Lead in Autopilot has no card for its own paid steps | Not changed (owner ruling). Documented in README "Live team": members are always Supervised, the lead follows its own mode. | none (documentation) |
| 4 | Reviewer tools vs docstring | Fixed in code: the reviewer may use only `get_review_evidence` and `submit_review`, so the docstring is true. | `test_reviewer_may_use_only_the_reviewer_tools`; `test_team_review.py::test_reviewer_tools_are_evidence_and_verdict_only` (updated) |
| 5 | `supported` evidence must be the claim's own | Fixed. The evidence call must be in that claim's `call_ids` (and, as before, read by the reviewer and in the packet). Other verdicts may still cite any read packet call of that worker. | `test_supported_needs_evidence_cited_by_that_claim` (both cases); `test_submit_review_rules` (extended) |
| 6 | `LiveBus` restarted ids after dropping a ring | Fixed. The last id of a dropped ring is remembered (up to 2,000 rings), so ids continue and `last_id` stays right. | `test_live_bus_keeps_the_last_id_when_it_drops_an_idle_ring` |
| 7 | SSE slot taken late | Fixed. The route takes the slot with an atomic check-and-take (`try_acquire_client`); `SseFrames` gives it back once (end, `close()` or being dropped unread). `agent_stream_max_clients` is capped at 16 (was 64). I did not set an explicit anyio limiter; with the cap at 16 the streams stay under the default 40 threads. | `test_the_sse_slot_is_taken_atomically_and_given_back_once` (12 threads, cap 3: exactly 3); `test_the_stream_cap_setting_is_at_most_sixteen`; `test_agent_routes.py` events tests updated (slot held in the route; 429 over the cap) |
| 8 | `cancel` `stop_jobs` default | Not changed (owner ruling). | none |
| 9 | Ledger written under a session lock | Fixed. `reserve` only marks the ledger dirty; the loop calls `flush_dirty()` after the session transaction ends. | `test_the_ledger_is_saved_after_the_session_lock_is_released` (probes the member's lock during the write) |
| 10 | Failed review shown as done | Fixed. A reviewer that ends (failed or cancelled) with no verdicts sets `review_state="failed"` (contract value added); the page says the review did not finish and the claims were not checked. | `test_a_reviewer_that_ends_without_verdicts_marks_the_review_failed`; page scan in `test_web_ui_assets.py` |
| 11 | No mark for unverified claim numbers | Fixed. Each verdict row carries `unverified_numbers`; the page shows a "⚠ unverified: ..." badge next to the claim. | `test_the_review_table_marks_claims_with_unverified_numbers_and_spend_reads_the_ledger`; page scan |
| 12 | Team spend and "started" test | Fixed. Team spend reads `ledger.spend`; a lane's spend counts paid calls by state (executing, succeeded, failed, unknown outcome), not by `idempotency_key`. | same test as 11 |
| 13 | Empty 200 stream and reconnects | Fixed. A finished lead gives 204; the page sets `S.es = null` when the browser closes the stream (`readyState === 2`), so there is no reconnect loop and the poll continues (it stops only when the lead and every member are finished). | `test_agent_routes.py::test_events_route_for_a_finished_session_is_204_and_takes_no_slot`; page scan |
| 14 | Format churn in `service.py` | Not changed (owner ruling). | none |
| 15 | Rollback note | Kept in README "Live team" and in the DEPLOY section below. | none |
| AGENTS.md | Stale "no Dockerfile or compose file" | Fixed (To-do item 4 now names the Dockerfile and compose file). Owner decisions untouched. | none |

## (b) Tests run (offline, targeted; full suite not run)
- 326 tests passed in one run: `test_team_review_fixes` (new, 10 test functions), `test_team_spawn`, `test_team_budget`, `test_team_approvals`, `test_team_review`, `test_team_misc`, `test_team_routes`, `test_settings`, `test_container_wiring`, `test_agent_routes`, `test_web_ui_assets`, `test_contracts_store`, `test_agent_boundaries`, `test_service`, `test_modes_limits`, `test_cancel_jobs`, `test_approvals`, `test_loop`, `test_loop_gating`, `test_policy_rules`, `test_prompts_context`, `test_steer`, `test_live_loop`, `test_converse_stream`, `test_smoke_path`, `test_context_compaction`, `tests/test_inherited_manifest.py`, `tests/mcp/test_mcp_server.py`.
- `ruff check .`: all checks passed. `ruff format` run on every file I touched. `scripts/inherited_manifest.py --write` run. `assistant.js` parses with esprima.
- Not run: the full suite, a browser, a live SSE connection, real Bedrock. The wake-up race is reproduced with a real thread and the ledger-write check with a lock probe; both are offline.

## (c) DEPLOY (for the owner)
1. **Pull.** On the server, in the project folder: `git pull`.
2. **`.env.docker`.** Copy the lines you need from `infra/server/ml-factory.env.example`. Teams start off. Stream (on by default, needs the IAM action below):
   ```
   ML_FACTORY_AGENT_STREAM=true
   ML_FACTORY_AGENT_STREAM_MAX_CLIENTS=8        # 1-16
   ```
   Team (leave `ML_FACTORY_AGENT_TEAM_ENABLED=false` until the IAM step is done and you want to try it):
   ```
   ML_FACTORY_AGENT_TEAM_ENABLED=false
   ML_FACTORY_AGENT_TEAM_MAX_WORKERS=3          # 2-4, at most MAX_CONCURRENT_SESSIONS minus 1
   ML_FACTORY_AGENT_TEAM_MODEL_IDS=us.anthropic.<model>,us.amazon.<model>   # one per family, at most 6
   ML_FACTORY_AGENT_TEAM_AUTO_WAKE=false        # false: the lead waits for you (Continue)
   ML_FACTORY_AGENT_TEAM_MAX_ACTIVE_AGENTS=2    # at most MAX_CONCURRENT_SESSIONS minus 1
   ```
   A wrong value stops the app from reporting healthy (see the `/health` check).
3. **IAM on the server role** (`infra/iam/control_plane_policy.json` is the template; apply it before turning streaming or teams on):
   - add `bedrock:InvokeModelWithResponseStream` next to `bedrock:InvokeModel` (without it the client falls back to plain Converse and the page polls);
   - add one model ARN per extra family listed in `ML_FACTORY_AGENT_TEAM_MODEL_IDS` (a member whose model has no ARN fails with a credentials error).
4. **Rebuild and start:** `docker compose up -d --build`.
5. **Health check:** `curl -s http://localhost:8000/health` (use your published port). It should report ok, not "degraded". Then `docker compose logs --tail 50` for startup errors.
6. **Browser try-out.**
   1. Open the Assistant and start a goal with streaming on: text should appear while it is written, and a message sent mid-work should show "queued" then "read at step N".
   2. Set `ML_FACTORY_AGENT_TEAM_ENABLED=true`, restart, and ask for a goal with two or three independent parts. Approve the "start workers" card (it shows count, labels and model ids).
   3. Watch the lane strip: one card per agent with status, stage, turns and spend; click a card to read that agent's transcript and click Lead to go back.
   4. Approve a worker's paid-step card from the lead page (it is marked "from <label>").
   5. When the workers stop, see "Waiting for you: the workers finished." and press Continue; approve the review card; read the review panel (verdicts, "⚠ unverified" marks, same-model warning) and the final answer notes.
   6. Reload mid-run, cancel a lead and see every lane cancel, and set `ML_FACTORY_AGENT_STREAM=false` to see that polling alone works.
7. **Rollback note.** `Session` forbids unknown fields, so code from before this change cannot read a session that has `team` (and the review state `failed` is new). Before rolling back: set `ML_FACTORY_AGENT_TEAM_ENABLED=false`, finish or cancel every team session, and only then deploy the older version. A member left running by a crashed process is not recovered alone: `POST /api/agent/sessions/<lead>/resume?agent_id=<member>` or cancel the lead.

## Unverified / left as is
- Nothing ran in a browser or over a real SSE connection; the `204` handling relies on the browser closing the stream for good (standard EventSource behaviour), which was not observed.
- Streams still use a thread each from the web server pool; the cap of 16 is the only guard, no explicit limiter was set.
- Model-turn cost is still in no spend number. Turn and tool-call caps can overshoot by about one per running member.
- A member already stopped at a limit does not restart when the lead's limit is raised.
