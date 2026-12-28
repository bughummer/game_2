# Review of docs/agent_live_team_design.md
Reviewer: independent worker. Report only. No test run, no code changed.
Refs are `file:line` in `ml_factory_2/` (backend/agent/ unless a path is given). "DOC" = the design file, by section.
"unverified" = I did not read that code or could not confirm it. A "~" before a line number means approximate.

## 1. Wrong or shaky premises
1. DOC B says `build_messages` "reads the transcript fresh from S3". False. `step()` loads once (loop.py:303) and passes that
   object to `_model_step` (loop.py:1268), which calls `build_messages(session, ...)` (loop.py:1283). A steer committed
   after line 303 is not in that call. `seen_seq` for the "taken" mark must come from the SAME object, not a new load,
   or a steer is marked taken without being sent.
2. DOC C4 says `runner.kick(lead)` wakes a lead in `WAITING_FOR_JOB`. It does not: `step()` returns PAUSED for any status
   other than RUNNING (loop.py:316). Only `service.resume` flips to RUNNING (service.py:340-358, and bumps epoch).
3. DOC C4 says the 15 s watcher is the backup wake. False: the watcher only calls `apply_observations`, so it sets
   `jobs_ready` and never sets RUNNING (watcher.py:94-110; "never write under the loop" at :95).
4. That wake also breaks an owner decision: "The server never resumes a session on its own after a job ends"
   (AGENTS.md, "Decisions made by the owner"). The design does not name the exception.
5. DOC C4 reuses `AwaitedJob(kind="worker")`. The contract needs `experiment_id` and `tool_call_id` (contracts/agent.py:222-230).
   `observe_jobs` calls `analysis.execution_status(experiment_id, execution_id)` for EVERY job (jobs.py:70-83). A worker job
   with no branch comes back `not_found`, a terminal failure state. `_side_effect_refusal` blocks mutating calls on any
   experiment with a running awaited job (loop.py:~935), so a placeholder experiment id could block real work.
7. DOC C7 uses `store.get_result` for evidence. `put_result` stores the FULL result (store.py:~281), not the model view that
   `_result_content` uses (context.py:~100). Serving `full` can expose URIs or rows. See 6.2.
8. DOC C3 "no recursion" relies on an allow-list, but `registry.definitions()` takes no argument today (loop.py:1280).
   Enforcement must also be at execution (the unknown-tool path, loop.py:~822), not only in the list shown to the model.
   Otherwise a model can call a hidden tool by name. Unverified for tools.py.
9. DOC A1 says `converse(..., on_event=None)` is additive. The Protocol is converse.py:156 and the stub is wiring.py:53.
   A test fake with a fixed signature breaks if the loop always passes `on_event`. Fakes seen use `**kwargs`
   (test_converse_client.py:36,168,244,289). test_converse_fixtures.py:57 and test_smoke_path.py:189: unverified.

## 2. Deadlock and race risks in the shared budget
1. Lock order is not achievable as written. `_costly_cap_error(s, ...)` runs inside the CHILD transaction (loop.py:716, 837)
   and `_start` bumps counters there (loop.py:886-890). DOC C5 `reserve` must run before that check, so it either nests
   child -> lead, or runs outside and races. `cancel_all` and `spawn` step 3 take lead -> child. Two threads then give
   ABBA on two RLocks (store.py:155-157). "Never hold lead while loading a child" is not enough: `cancel_all` writes children.
2. Fix shape: one team ledger with its own lock that never takes a session lock. Order: child lock, then ledger lock,
   and the ledger lock is a leaf. Persist it to S3 at coarse points.
3. Double counting: `_start` already adds `costly_tool_calls` and spend to the child (loop.py:886-890). DOC C5 adds to the
   lead too. The doc does not say which one the cap reads, or that `charge` must skip costly fields.
4. Gate input spend: `session_spend_usd` comes from the child `s`. DOC C5 says "lead spend + reservations" but names no
   call site. Unchanged, each child counts its own spend against the same Autopilot grant (policy.py:~74-85).
5. Every child turn writes the whole lead JSON plus the owner index (store.py:~190-205). 4 agents give many S3 PUTs and
   `SessionPersistError` retries on one key. Persist the ledger separately.
6. Lost wake: the later child sees both terminal (safe), but the kick is useless until the status flip in 1.2 exists.
7. Runner pool of 4 (config.py:189) is shared by ALL users. Lead + 3 workers + reviewer = 5 agents. Tasks queue FIFO
   (runner.py:83). It is starvation, not deadlock, since the lead frees its thread on PAUSED. But one team can hold all
   4 threads and a second user's session waits behind whole model streams.
9. Active time counts only RUNNING (AGENTS.md; limits.py:~196). A lead in WAITING_FOR_JOB accrues none, so the 2 h cap
   never fires while workers run. Workers' clocks are separate. Team wall time is unbounded by the stated cap.

## 3. Ways a paid step skips the approval card
1. `start_workers` and `start_review` are MUTATING + `changes_config`. In Autopilot the gate returns EXECUTE (policy.py:77-80).
   Three paid agents start with no card. Model turns are not in `estimated_spend_usd` (DOC cross-cutting risk 3).
2. Children copy `mode` and `autopilot` from the lead (DOC C3). A child in Autopilot runs costly calls under the lead's
   grant (policy.py:~81-95) with no card, and 2.4 makes that grant per child.
3. Pre-set `Plan(accepted_at=now)` satisfies gate rule 1 (policy.py:46). Worker briefs are written by the lead model at
   run time. The user approved the lead's plan, not these briefs.
4. `reserve(estimate)` with an unknown estimate has no rule in the doc. It must fail closed (policy.py:~88 already does).
5. The 15 min approval sweep runs for a child only when it steps (loop.py:306-311) or is fetched itself (service.py:~403).
   The lead view built from `store.load` (DOC D) can show an expired card. Unverified for the decide path.
6. The idempotency key includes `session_id` (loop.py:860). Two workers can start the same training with different keys.
   Add a team-level dedupe on (tool, args_hash).

## 4. Reviewer independence gaps
1. The lead calls `start_review` and reads verdicts. It can skip it, pass a subset, or omit contradicted claims from
   `final_answer`. DOC C7 only adds them to `notes`.
2. The worker picks its own claims and `call_ids` (DOC C2 `submit_report`). Claims it leaves out are never checked.
3. `submit_review` checks only that `evidence_call_id` is a done call of the worker. Nothing checks it supports THAT claim.
4. Same-model fallback is allowed: same system prompt, tools and owner. A UI flag is not independence.
5. The packet holds worker-written claim text, injected into another model's goal. Wrap it as untrusted data (results.py `envelope`).
6. Nothing stops reviewer READ tools from reaching the worker's transcript text. Unverified.

## 5. Steering and Bedrock ordering
1. A steer sent while the model call is in flight arrives after that turn's tool calls are chosen. They still run and need cards
   before the steer is read ("stop", "do not train" come too late). Check untaken steers before `_process_pending` (loop.py:503).
2. A steer accepted while RUNNING, with no epoch bump, can land after the turn that ends or pauses the session
   (`WAITING_FOR_USER`, loop.py:1255). The HTTP call says OK and the steer is never read. `_apply_turn` must see it and continue.
3. Buffering the steer after tool results is right: `_append` merges same-role parts (context.py:68-72) and Bedrock wants tool
   results first. Needs a test with several steers plus a `job_update` in one user part.
4. Compaction (`_summary_text`, context.py:~250) cuts user text to `_USER_TEXT_CHARS`. A taken steer can lose its words.
5. A steer in `waiting_for_approval` or `waiting_for_job` kicks nothing; "next step" may be hours away. Say so in the UI.
7. A `max_tokens` stop today drops partial tool use and asks again (loop.py:~1325). `parse_stream` must do the same. Unverified.
8. A5 covered one short reply: no tools, no cache points, one delta. The "within 1 s" goal has no evidence yet.

## 6. Platform-rule problems
1. Numbers from the engine only: `text_delta` shows raw model text before narration grounding (narration.py; used near
   loop.py:1321). `Lane.detail` and `report_summary` (DOC D) are model text. Label previews "draft" or hide digits until commit.
2. Model never sees URIs or rows: serve `model_view` only, through `scrub_sensitive` and `envelope` (see 1.7). The 64-char
   hold-back in A1 can still miss; the doc admits it.
3. Only config.py reads env: the design obeys (DOC E slices 2, 3). `agent_team_model_ids` needs parsing and bounds in config.py:~318.
4. layout.py: "none planned" is plausible. Reading a child's results needs `AgentLayout.for_session(root, child_id)` (store.py:150).
   Confirm no path is built by hand.
5. IAM: control_plane_policy.json:50-53 allows `bedrock:InvokeModel` on ONE `${BEDROCK_MODEL_ARN}`. Streaming needs
   `InvokeModelWithResponseStream`, and each extra family in `agent_team_model_ids` needs its ARN (AGENTS.md to-do 4).
   The doc covers the action, not the ARNs.
6. Live prices: the doc says budgets use live prices. Good. Model-turn cost has no source yet; use measured tokens with a live price, no constants.

## 7. Tests that would break or need editing
- test_prompts_context.py:62 pins `SYSTEM_PROMPT_VERSION == "1"`. The bump must edit it.
- test_agent_routes.py:263 builds the `/agent/config` dict, so a new `stream` key changes it. test_agent_routes.py:308 pins route order.
- test_web_ui_assets.py:19 (`_HTML_SINKS`) and :38 ("only defined routes"): the `EventSource` URL and `?agent=` must match `routes()`. Unverified.
- `Session` is `extra="forbid"` (contracts/agent.py:32). Adding `team` loads for new JSON, but old code cannot read a session
  that has `team`, so there is no rollback after a deploy that wrote one. test_contracts_store.py (~:491): unverified.
- A StreamingResponse route does not fit `_agent` handlers, which return `JSONResponse` and map errors (routes/agent.py:54-75).
  It needs its own wrapper and error test.

## 8. Five changes I would make, ranked
1. Replace per-session counters with one team ledger (leaf lock, no nested session locks). Say where `reserve` runs relative
   to loop.py:837 and loop.py:886, and feed `session_spend_usd` from the ledger. Fixes 2.1-2.5, 3.2.
2. Decide the lead wake with the owner. Either allow one named exception to "server never resumes" (write it in AGENTS.md) and
   flip the lead to RUNNING in `on_child_pause`, or park the lead in `WAITING_FOR_USER` and let the page resume it.
   Without this a run never finishes (1.2, 1.3, 1.4).
3. Make `start_workers` and `start_review` approval-always like `always_approve` (policy.py:~56). Show worker count and a token budget
   on the card, and force children to Supervised, or one card per child. Fixes 3.1-3.3.
4. Make review code-driven: the engine starts it for every worker, claims come from the worker's tool results by code, `final_answer`
   waits for verdicts, only `model_view` is served, and it fails closed with no second model family. Fixes 4.1-4.5, 1.7.
5. Harden steering and streaming: build messages and `seen_seq` from one snapshot; do not finish or run queued tool calls while a
   steer is untaken; label stream text "draft" until commit; add tool-use and long-reply stream tests before promising 1 s.
   Fixes 1.1, 5.1, 5.2, 6.1.

Not checked: tools.py, narration.py, results.py, executor internals, auth for EventSource, exact fakes in test_loop*.py, assistant.js beyond lines 261-298.
