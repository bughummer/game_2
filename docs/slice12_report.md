# Slices 1-2 report: steering and streaming

Nothing was committed or pushed. Work followed `docs/agent_live_team_design.md` (A, B, E slices 1-2) and the review items in `docs/design_review.md` (1.1, 1.9, 5.1-5.8, 6.1).

## Files changed

New:
- `backend/agent/steer.py`: steer constants and helpers (`is_steer`, `mark_taken`, `place_late`, `sort_key`, `untaken_count`).
- `backend/agent/live.py`: `LiveBus` (in-memory ring, 200 events or 60 s per session), `StreamPublisher` (scrub plus 64-char hold-back, `draft: true`), `sse_frames`.
- `tests/agent/test_steer.py`, `tests/agent/test_converse_stream.py`, `tests/agent/test_live_loop.py`.

Edited (additive):
- `backend/agent/service.py`: `send_message` stores a steer while the session is running, waiting_for_approval or waiting_for_job (`_steer`). `waiting_for_user` keeps the old path. No epoch bump, audit `agent_steer` (text hash only), max 5 unread steers, max 2000 chars.
- `backend/agent/context.py`: a steer between a tool call and its result is held and put after the results in the same user message. Steer text is framed `[Steer from the user while you were working] ...`. Compaction keeps a steer whole (plain user text is still cut at 200 chars). Order uses `sort_key`.
- `backend/agent/loop.py`: `seen_seq` comes from the same `session` object `step()` loaded and passed to `build_messages`; `_apply_turn(..., seen_seq=)` stamps only steers up to that seq as taken. If a steer arrived during the model call, a text-only reply does not complete the session (CONTINUE) and `place_late` puts the steer after that turn. Before running queued calls, `_defer_for_steer` gives unapproved, not-yet-started calls a `deferred` result when an unread steer exists. `_after_resolution` does not pause (WAITING_FOR_USER) while a steer is unread. `_model_step` builds a `StreamPublisher` only when `loop.live` is set and the client has `supports_stream`; it sends `discard` on error or on a dropped result.
- `backend/agent/converse.py`: `parse_stream`, `_usage` helper, `BedrockConverseClient.converse(..., on_event=)` using `converse_stream`; `supports_stream = True`; retry after deltas emits `discard`; `AccessDeniedException` on the stream falls back to plain Converse for the client's life. `parse_stream` on `max_tokens` drops unfinished or unparseable tool uses; bad JSON gives `{}` as in `parse_response`.
- `backend/agent/store.py`: `on_commit` hook called after each saved transaction (errors suppressed).
- `backend/agent/view.py`: `SessionView.steers_taken` (steer seq to model turn), default `{}`.
- `backend/agent/wiring.py`: creates the `LiveBus` when `agent_stream` is true.
- `backend/config.py`: settings below.
- `backend/api/routes/agent.py`: `GET /agent/sessions/{id}/events` with its own `_stream` wrapper (enabled check; errors before the first byte map to JSON via `safe`; 429 `TOO_MANY_STREAMS` over the cap; finished session gives an empty stream; `Cache-Control: no-cache`, `X-Accel-Buffering: no`; honors `Last-Event-ID`). `/agent/config` gains `stream`.
- `backend/api/ui/assistant.js`, `assistant.css`: steer chip (`You (steer)`: queued, then `read at step n`; text says it is read at the next step, after you act or the job ends, when waiting), button label `Steer` while steerable, `EventSource` with draft preview (`Assistant (draft)`), commit event triggers one debounced GET, poll slows to 5 s only while the stream delivered in the last 20 s. No HTML assignment.
- `infra/iam/control_plane_policy.json`: added `bedrock:InvokeModelWithResponseStream` to the existing statement.
- `tests/agent/test_agent_routes.py`: config pin extended (`stream`), events route added to the shared session-route tables (owner, 404, disabled), four new events tests.
- `tests/inherited_manifest.json`: rewritten with `scripts/inherited_manifest.py --write`.
- `ruff format` also reformatted `loop.py`, `service.py`, `test_agent_routes.py` and other touched files, so those diffs are larger than the logic change.

## Settings added
- `ML_FACTORY_AGENT_STREAM` (default true): stream replies and open the SSE route. False means poll only.
- `ML_FACTORY_AGENT_STREAM_MAX_CLIENTS` (default 8, range 1-64).
Not added to `infra/server/ml-factory.env.example`.

## IAM note
The server role needs `bedrock:InvokeModelWithResponseStream` on the same model ARN as `InvokeModel`. The repo policy now lists it. If the role lacks it, the client falls back to plain Converse and the page keeps polling (no failure).

## Tests run (offline, targeted) 
- `tests/agent/test_steer.py` (9), `test_converse_stream.py` (19), `test_live_loop.py` (3), `test_agent_routes.py`, plus `test_service`, `test_loop`, `test_loop_gating`, `test_context_compaction`, `test_prompts_context`, `test_settings`, `test_web_ui_assets`, `test_agent_boundaries`, `test_container_wiring`, `test_contracts_store`, `test_converse_client`, `test_converse_fixtures`, `test_smoke_path`, `test_smoke_wiring`, `test_modes_limits`, `test_cancel_jobs`, `test_jobs_recovery`: all passed in one run, no failures.
- `tests/test_inherited_manifest.py`, `tests/mcp/test_mcp_server.py`: passed.
- `ruff check .`: all checks passed. `ruff format --check` clean for every file I touched (28 other files were already unformatted before and were left alone).
- The full suite was not run.

## Real calls (profile canvas, us-east-1, `us.anthropic.claude-sonnet-5`, no temperature)
Run through the real `BedrockConverseClient.converse(on_event=...)`.
1. Tool-use stream (one `get_row_count` tool): works. `parse_stream` returned the same `ConverseTurn` shape: `stop_reason=tool_use`, usage 512 in / 107 out, arguments fully parsed (`dataset_id` and `note`). `tool_start` event at 3.80 s, stream end at 4.77 s; no text before the tool block.
2. Long reply (~300 words requested, 650 output tokens): 142 text deltas, first delta at 0.80 s, last at 7.89 s, `end_turn`.
3. Steer next to tool results (plain Converse): a user message `[toolResult, text]` is accepted and the model followed the steer text (`STEERED 120`). A user message with the text BEFORE the toolResult is rejected with `ValidationException`. So the "results first, steer after" rule is verified.

## What the 1-second claim rests on
Proven: the model's first text delta arrives about 0.8 s after the request and deltas keep coming, so text can reach the server within 1 s of being produced. A steer is read at the next model call (offline tests), not mid-call.
Not proven: delivery to a browser within 1 s. No server was started, no browser was used, and no SSE connection was timed end to end. The held-back 64 characters delay the tail of a text block until more text or the block end. A tool-use turn shows only the tool name, late in the turn (3.8 s in the real call), because the model wrote no text first.

## Unverified or not done
- No JavaScript runtime. `assistant.js` parses with esprima (installed to a temp folder, not the venv); behavior in a browser, `EventSource` reconnect with `Last-Event-ID`, and SSE through the SSH tunnel or a proxy are untested.
- The SSE route was tested for headers, cap, errors and the frame generator, not over a live HTTP connection. A sync generator runs in Starlette's thread pool and blocks one worker per open stream; after a client disconnects it ends within one 15 s wait.
- Cancel does not close a stream mid-call; the epoch check drops the result and `discard` is published.
- The count of partial JSON pieces in the real tool-use stream was not recorded; folding is covered by an offline test with pieces.
- The scrubber hold-back (64 chars) can miss a very long secret split across deltas. The committed entry replaces the draft and is the only source of final numbers. Draft text is labelled `Assistant (draft)` in the page and `draft: true` in events.
- `steer_taken` is not a live event. The chip updates on the next poll or commit read.
- A steer stored in waiting_for_approval or waiting_for_job stays queued until the next model step; a deferred call can happen only for calls with no approval attached.
- The full AgentLoop was not run against real Bedrock, only the client.
- `tests/fixtures/pre_agent_surface.json` and the MCP tool list were not touched by this work (the +1 line in the fixture was already in the working tree).
