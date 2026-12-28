# Code review: live-team build
Reviewer: independent worker. Report only; no code changed. Date: 2026-12-27.
Run: `ruff check .` clean. 10 test files (team_approvals, team_budget, team_misc, team_review, team_routes,
team_spawn, steer, live_loop, converse_stream, web_ui_assets) all pass. No browser, no real SSE, no AWS.
Line numbers are the working tree now. "Read" means read in code, not run.

## Verdicts on the goal conditions

| # | Condition | Verdict |
|---|---|---|
| 1 | Text and tool steps stream within ~1s; 1s poll stays | Met (two caveats below) |
| 2 | A mid-work message is taken at the next step and shown as a steer | Partly |
| 3 | Lead starts >=2 workers plus an independent reviewer; page shows lanes | Partly |
| 4 | Shared spend/turn/time limits; every paid step needs a card, also in Autopilot | Partly |
| 5 | Deploy readiness (config.py only, env example, README, compose) | Met (one stale doc line) |
### 1. Streaming: met
- Text deltas and tool names go from `converse.py:523-531` (`converse_stream`) through `StreamPublisher`
  (`live.py:157-212`) to `LiveBus` and an SSE route (`routes/agent.py:181-212`). The page opens
  `EventSource` at `assistant.js:368-385`.
- Poll stays: `assistant.js:296-303` only slows it to 5s while the stream delivers, and goes back to
  `web_poll_seconds` after 20s of silence. `agent_stream=false` and an IAM denial both fall back
  (`converse.py:540-543`).
- Tool arguments are never streamed (`live.py:179-188`); text passes `scrub_sensitive` first (`live.py:193`).
- Caveats: replies under 64 characters (`HOLD_BACK`, `live.py:33`) show only when the call ends. Tool
  results show after a `commit` event plus a 150 ms debounce and one GET (`assistant.js:476-485`); fine.
### 2. Steering: partly
- A steer is saved without an epoch bump (`service.py:335-340`, `359-385`), the model reads it on its next
  call (`context.py` via `steer.sort_key`), `mark_taken` stamps it (`loop.py` `_apply_turn`), and queued
  calls without approval are deferred (`loop.py:520-555`). A final reply is not accepted while a steer is
  untaken (`loop.py:1326`, `_apply_turn` `steered_late`). The page shows "read at step N" (`assistant.js`
  `steerState`). Met for a running session.
- Not met for a waiting session: while `waiting_for_approval` or `waiting_for_job` the steer is only saved
  and the session is not kicked (`service.py:335-338`). It is read after the user acts or the job ends. For
  a lead waiting on its team that can be long. The page says so ("queued: read at the agent's next step").
- A steer goes to the lead only; a worker cannot be steered (`routes` has no `agent_id` on messages).
### 3. Team and reviewer: partly
- Met: `start_workers` takes 2-4 specs (`tools_team.py:44`), always needs a card (`policy.py:59-60`),
  spawns each as its own session (`team.py` `spawn_workers`), up to `agent_team_max_active_agents` run at
  once (`TeamLedger.request_slot`). The reviewer is spawned by code from a packet built by code
  (`build_claims_packet`), prefers a different model family (`team.py:594`), and every claim needs a verdict
  (`tools_team.py:170-215`). The lead cannot finish before workers stop and a review exists
  (`loop.py:1649-1661`). Lanes with status, stage and spend come from `view.py:95-135`, `250-320`.
- Partly: the reviewer is "independent" only in packet and model. Its verdict is a model judgement. Code
  checks only that the evidence call was read (`tools_team.py:187-202`), not that it is one the claim cites
  or that it supports it. Numbers inside claims are checked by code (`unverified_numbers`), good.
- Partly: with the default `agent_team_max_active_agents=2` and 3 workers, the third waits in a queue.
  That is by design but it is not "parallel" for 3.
- Page lanes: read only. Nothing ran in a browser (`slice56_report.md` says so). I found no undefined
  names in the lane code I read (`closeStream`, `openStream`, `closeStreamSoon`, `clearLive`, `N.lanes`
  all exist) and field names `team.lanes`, `team.finished`, `steers_taken`, `agent_id` match `view.py`.
  The rest of `assistant.js` (382 changed lines) was not line-read: unverified.
### 4. Shared limits and approvals: partly
- Shared caps: costly count and spend are checked and charged in one locked step (`team.py:236-262`,
  called from `loop.py:928`); turns and tool calls are team-wide (`team.py:218-229`); time uses one team
  span. A member never inherits Autopilot (`team.py:626`, `loop.py:1635-1641` gates it as Supervised).
  An unpriced paid step is refused for members (`CODE_TEAM_NOT_PRICED`). Duplicate paid calls across
  members are refused.
- Not met: the lead itself in Autopilot still runs paid steps with no card (`loop.py:1635` returns
  `s.mode` for the lead; `policy.py:79-90`). That is the older owner decision, but the goal text says
  "including in Autopilot". Decide: either accept for the lead, or gate the lead as Supervised when it has a
  team.
- Not met: model-turn token cost is in no spend number (`slice56_report.md` admits it). Worker model calls
  are unpaid in the cap, so "shared spend limit" covers engine paid steps only.
- Overshoot: turn/tool caps may overshoot by one per member (`team.py:218` docstring).
### 5. Deploy: met
- All new settings are in `backend/config.py:193-209`, with validation (`config.py:303-326`, ranges at
  `382-384`). `infra/server/ml-factory.env.example` and the README "Live team" section list them.
  `infra/iam/control_plane_policy.json` adds `InvokeModelWithResponseStream`.
- `docker compose up -d --build` copies `backend`, `ml_engine`, etc. (`Dockerfile`) and installs the package
  with `backend*` (`pyproject.toml:48`), so the new modules ship. Compose reads `.env.docker`, which is
  copied from the example. Teams default off. One process only (sessions assume it).
- Stale: `AGENTS.md` still says "there is no Dockerfile or compose file" (To-do item 4). Update.
- Extra model families need IAM ARNs (documented, not applied).

## Must-fix

1. Lost wake-up for the lead. `team.py:1132` returns from `_merge_into_lead` without taking the lead
   lock when a worker failed or was cancelled; `_maybe_wake` then reads the lead as still running
   (`team.py:1159`) and returns, while the lead (which checked `pending_work()` just before, `loop.py:1335`)
   goes to `WAITING_FOR_JOB` (`loop.py:1663`). Nobody wakes it. Fix: in `_wait_for_team`, re-check
   `pending_work()` after the status is saved and wake at once, or have `_maybe_wake` always take the lead
   lock first. Read, not reproduced.
2. A user cannot raise a limit for a team. `TeamLedger.limits` is the object captured at spawn
   (`team.py:156`); `raise_limit` makes a new object on the lead only (`service.py:1226`). After
   "continue after limit" the ledger still stops the team (`team.py:218-229`, `team.py:236`), and the
   workers keep their old limits. Fix: on a raise, set `ledger.limits = s.limits` (and the members').

## Should-fix

3. Lead in Autopilot runs paid steps with no card (`loop.py:1635`). Fix: `_gate_mode` returns SUPERVISED
   for a lead with children, or document the exception in the README and the design.
4. The reviewer can call any READ tool on the lead's experiments (`team.py:414-427`), but the module
   docstring says it "can read nothing else" (`team.py:22`). Either the code or the doc is wrong. Fix: pick
   one; for strict independence allow only `REVIEWER_TOOLS`.
5. Verdict "supported" does not require the evidence call to be cited by that claim (`tools_team.py:197`).
   Fix: require `evidence_call_id in claim.call_ids` of that claim, or at least in that worker's packet.
6. `LiveBus` drops an idle ring after 300 s and its ids restart at 1 (`live.py:80`, `122-125`). A client that
   waited through a long job holds a large `after` id and never sees new events until it reconnects. Fix:
   keep `last_id` when dropping, or drop only rings with no waiting client.
7. SSE slot count is checked in the route (`routes/agent.py:196`) but taken when the generator first runs
   (`live.py:135`): two requests can both pass. Each stream holds one worker thread of the shared pool for
   its whole life. Max is 64 by validation (`config.py:382`), above the usual 40-thread pool. Fix: cap the
   setting at ~16 or take the slot in the route; set the `anyio` limiter explicitly. Unverified in a run.
8. `cancel` now defaults `stop_jobs=True` (`service.py:1270`, `routes/agent.py:285`) and `ml_factory_cli`
   changed too. This is outside this project's scope and changes an existing API default. Fix: confirm
   with the owner (the docstring cites a 2026-12-25 decision) and note it in the README.
9. Persist under a session lock: `reserve` writes the team ledger to S3 (`team.py:496-497`) while the
   caller holds the member's session RLock (`loop.py:928`). No deadlock found (the ledger lock is a leaf),
   but a slow S3 write blocks that session and any `get_session` waiting on it. Fix: persist after the
   transaction ends.
10. Reviewer end state: a failed or cancelled reviewer sets `review_state="done"` with empty verdicts
    (`team.py:1140-1146`). The final notes then say "claim not reviewed", which is honest, but the page
    shows "done". Fix: set `"failed"` when no verdicts exist.
11. Claim text in the review table and notes is the worker's own words (`view.py:290-300`). Numbers in it are
    model-made. `unverified_numbers` is kept in the report but the lane/verdict table does not show it.
    Fix: show a mark next to a claim whose `unverified_numbers` is not empty.

## Nit

12. `view.py:307` team spend is the max of members' counters and can lag; `view.py:284` uses `idempotency_key` as "started". Fix: read `ledger.spend`; test call state.
13. With the lead terminal and members running, the browser reconnects every ~3 s and gets an empty 200 (`routes/agent.py:206`). Fix: 204.
14. `service.py` has ~80 lines of unrelated `ruff format` churn; revert for a clean diff.
15. `Session.team` cannot be read by older code (rollback risk, already stated in the reports). Keep the
    note in the deploy steps.

## Checked and fine
- Locks: ledger lock is a leaf (`team.py:154-160`); members are read with `store.load` (no lock);
  `_cancel_members` opens one transaction at a time (`service.py:1296-1313`); `on_commit` runs under the
  session lock and takes only the bus lock (`store.py` `transaction`). Tool handlers run on a snapshot, not
  inside a transaction (`loop.py:563-651`), so `_attach` does not nest. No deadlock found.
- Leaks: reviewer packet, claims and team texts pass `scrub_sensitive` (`team.py` packet build; I ran it:
  `s3://...`, signed URLs and AKIA keys are redacted even with an empty `ScrubContext`). Stream text is scrubbed
  with the 64-char hold-back. `TeamView` and `LaneView` carry no URIs or packet. `team.packet` is stored on the
  reviewer's session but not in any view (read in `view.py`).
- Approval skips: `team_start` gate is before the autopilot branch (`policy.py:59`); the engine-queued
  `start_review` goes through the same gate (`loop.py:1659`); allow-list is checked again at execution
  (`loop.py` `_tool_allowed` at step 3); `agent_id` routes check lead, member and owner (`service.py`
  `_agent_target`).
- Platform rules: no price constants added; team ledger path is in `layout.py:556-559`; `ml_engine` imports
  nothing from `backend`; env read only in `config.py`. `pre_agent_surface.json` has one added line,
  `POST /experiments/{experiment_id}/stop`, and `routes/experiments.py` +17 lines: both are said to predate
  this project (`slice12_report.md:61`); I cannot confirm that from git (uncommitted). MCP tool list: no change
  seen in `mcp_server` (not in `git status`).
- Tests: the team tests use fake model clients, so they prove the engine logic, not Bedrock streaming or a
  browser. `test_converse_stream.py` feeds hand-made events, not a recorded Bedrock stream. Untested: SSE over
  HTTP, the lost wake-up race (#1), limit raise on a team (#2).

## Not checked
Browser behaviour, real SSE, real Bedrock multi-agent run, full `assistant.js`, `prompts.py`, `execute.py`
beyond the diff, `experiments.py` +17 lines, `ml_factory_cli` changes, full test suite.
