# ML Factory 2: live-team agent design

Status: design only. Nothing here is built. Read-only study of `backend/agent/`, `backend/api/routes/agent.py`,
`backend/api/ui/assistant.js`, `AGENTS.md`, `tests/agent/`. Working tree already had uncommitted edits
(service.py, context.py, prompts.py, routes, app.js, assistant.js, `tests/fixtures/pre_agent_surface.json`
+1 line `POST /experiments/{experiment_id}/stop`); this design does not touch them.

## 0. Facts the design rests on

- One session = one S3 JSON (`SessionStore`, `store.py`). `transaction(sid)` = in-process `RLock` per id,
  load, mutate, save with ETag check (`SessionConflict`). Every write is the whole document + owner index.
- `AgentLoop.run(sid, holder)` takes a lease, loops `step()`. `_model_step` calls `converse.converse(...)`
  OUTSIDE a transaction, then `_apply_turn` inside one; a result is dropped if `epoch` or status changed.
- `ThreadAgentRunner`: pool of `agent_max_concurrent_sessions` (4) threads, one thread per session id.
- `send_message` today only works in `WAITING_FOR_USER` and bumps `epoch`.
- `build_messages` (`context.py`) merges consecutive same-role entries into one message.
- Poll: `assistant.js poll()` -> `GET /agent/sessions/{id}?after_seq=N` every `web_poll_seconds` (1.0).
- IAM (`infra/iam/*.json`) allows only `bedrock:InvokeModel`. Streaming needs `bedrock:InvokeModelWithResponseStream`.
- AGENTS.md: sessions assume ONE backend process (lease). The design keeps that assumption.

## A. Streaming

### A1. ConverseStream in `converse.py` (additive)
- `ConverseClient.converse(..., on_event: Callable[[LiveEvent], None] | None = None)`. `None` = today's path.
- With `on_event`: `self._boto().converse_stream(**request)` (same `build_request`, same cache points,
  same temperature/cache-point fallback, same `classify_error`). Fold the stream into the SAME `ConverseTurn`
  with new `parse_stream(events, model_id)`; `loop.py` `_apply_turn` is unchanged.
- Stream events (Bedrock): `messageStart`, `contentBlockStart{start.toolUse{toolUseId,name}}`,
  `contentBlockDelta{delta.text | delta.toolUse.input (partial JSON string)}`, `contentBlockStop`,
  `messageStop{stopReason}`, `metadata{usage,...}` (usage has `cacheRead/WriteInputTokens`, same mapping as
  `parse_response`). Tool input = concatenated partial strings, `json.loads` at `contentBlockStop`; bad JSON -> `{}`
  (same as `parse_response`). Usage comes only from `metadata`; if missing, tokens 0 and log once.
- Retry: a transient error before the first delta retries as today. After deltas were sent, retry the whole
  call and emit `{"type":"discard","turn":n}` first. Never resume mid-stream.
- `on_event` is called from the stream thread; it must not block (bus append only, see A2).
- Text is scrubbed before it leaves the process: `scrub_sensitive(chunk_buffer, ScrubContext)` on a rolling buffer
  (hold back the last 64 chars so a URI split over two deltas is still caught). Tool-call args are NOT streamed;
  only `tool_start{name}`. A scrubber miss is bounded because the committed entry replaces the preview (A4).
- Client wiring: `BedrockConverseClient.from_settings` unchanged. Setting `agent_stream` (bool, default True) in
  `backend/config.py`; when False `on_event=None`. Add `bedrock:InvokeModelWithResponseStream` to
  `infra/iam/control_plane_policy.json` (additive). If AccessDenied on stream, fall back to `converse()` for the
  client's lifetime (same pattern as `_rejects_cache_point`).

### A2. Live bus: `backend/agent/live.py` (new, in-memory)
```
class LiveBus:  # one per process, owned by AgentContainer
    publish(sid, ev: dict) -> int            # live_id, monotonic per session
    wait(sid, after: int, timeout: float) -> list[dict]   # Condition-based, thread-safe
    # ring buffer: last 200 events or 60 s per session; dropped when the session is terminal for 5 min
```
Events (all JSON, <=2 KB, no URIs):
```
{"id":17,"sid":"…","agent":"lead|<child sid>","type":"text_delta","turn":4,"text":"…"}
{"id":18,…,"type":"tool_start","turn":4,"tool":"train_model","call_id":"tooluse_…"}
{"id":19,…,"type":"discard","turn":4}                  # preview void (retry, epoch change, cancel)
{"id":20,…,"type":"commit","last_seq":42,"revision":31,"status":"running"}   # durable state advanced
{"id":21,…,"type":"steer_taken","seq":40,"turn":5}
{"id":22,…,"type":"agent","agent":"w1","status":"running","stage":"EDA"}      # lane change (section D)
```
`commit` is published by `SessionStore.transaction` after a successful `save` via an optional
`on_commit(session)` callback (set in `wiring.py`). Previews are never the source of truth.

### A3. Transport: SSE route, poll stays
- New route in `routes()` of `backend/api/routes/agent.py`: `GET /agent/sessions/{id}/events?after_live=N`.
  Starlette `StreamingResponse(media_type="text/event-stream")`, async generator calling
  `await asyncio.to_thread(bus.wait, sid, after, 15)`; emits `id: <live_id>\ndata: <json>\n\n`; a `: ping` comment
  every 15 s; closes on terminal status or client disconnect. Owner check via the same service call as `_get`.
  Header `Cache-Control: no-cache`, `X-Accel-Buffering: no`.
- Why SSE not websockets: one-way, works through the SSH tunnel and the existing `X-ML-Factory-User` rule
  (dev identity is configured server-side, so `EventSource` needs no header). If real auth later needs a header,
  switch the client to `fetch` + `ReadableStream`; server unchanged.
- `/agent/config` gains `stream: bool` (additive key). `tests/agent/test_agent_routes.py::test_config_reports_poll_intervals_and_flags`
  must be extended, not loosened.
- Thread cost: each open SSE holds one `to_thread` worker. Cap open streams per process at 8 (setting
  `agent_stream_max_clients`); over the cap -> 429 and the page keeps polling.

### A4. Page fallback and consistency
- `assistant.js`: after `openSession`, open `EventSource`. Keep `poll()` exactly as is. While SSE delivered any
  message in the last 20 s, `schedule()` uses 5 s instead of 1 s; on `error`/silence >20 s it returns to
  `web_poll_seconds`. The poll is also the recovery path after SSE reconnect (`after_seq` already dedups via `S.seen`).
- On `commit` the client immediately calls the existing GET with `after_seq=S.lastSeq` (no new view code).
- Preview node: one `div.as-live` per (agent, turn), appended text on `text_delta`, removed on `discard` or when an
  `assistant_text`/`tool_call` entry with the same turn arrives in `apply()`. No HTML assignment (guarded by
  `test_no_html_assignment`): use `textContent`.
- S3 consistency: only `_apply_turn` writes transcript text; deltas are never persisted. A crash mid-stream leaves
  the session as before the turn (current behaviour). Epoch change/cancel: the loop discards the result and
  publishes `discard`. Multi-process: bus is per process, so another replica gives no live events; the poll covers it.
- Cancel during stream: `AgentService.cancel` also calls `bus.publish(discard)`; `converse_stream` checks
  `bus.is_cancelled(sid)` between events and closes the stream (saves tokens).

### A5. ConverseStream check on `us.anthropic.claude-sonnet-5`
VERIFIED (2026-12-27, boto3 profile `canvas`, us-east-1, no tools, no `temperature`, `maxTokens` 60). The first attempt
failed on an expired SSO token; after the owner's login the call succeeded. `converse_stream` is accepted for the model and
IAM allows it for this profile. Observed: events `messageStart, contentBlockDelta, contentBlockStop, messageStop, metadata`;
`stopReason=end_turn`; usage `{inputTokens 21, outputTokens 32}`; text `'1\n2\n3\n4\n5'`.
Timing: first delta at 3.94 s, stream end at 3.99 s, i.e. this short reply arrived as one delta block. Plan for it: the
page must not assume many small deltas; the 1 s poll and `commit` event already cover a reply that lands in one piece.
Latency win may be small for short replies; measure on a long reply and on a `toolUse` turn (not tested here) before
promising "within 1 s" for text. Tool-use streaming and cache-point fields in `metadata` are still untested.
Note the IAM json in the repo lists only `bedrock:InvokeModel`; the profile's role allowed the stream call, but the
server role must be checked before deploy.

## B. Steering

- Entry: `AgentService.steer(who, sid, text)` (new) used by `POST /agent/sessions/{id}/messages` when status is
  `running`, `waiting_for_approval` or `waiting_for_job`. `waiting_for_user` keeps today's `send_message` path.
  Same `validate_text` + `scrub_sensitive`. Other statuses -> `ConflictError(reason="not_steerable")`.
- Storage (no contract change, `TranscriptEntry.data` is free-form):
  `TranscriptEntry(kind="user_message", text=text, data={"steer": True})`. NO `epoch` bump: an in-flight model call
  is not thrown away. Audit event `agent_steer` (text hash, not text) via existing `audit`.
- Where the loop takes it: every `step()` ends in `_model_step` -> `build_messages(session, ...)`, which reads the
  transcript fresh from S3, so a steer committed any time before the next model call is included. That is "next step".
  A steer that lands during a tool run is taken by the following `_model_step`; during a model call, by the call after.
- `context.py` change (additive): in `build_messages`, a `user_message` with `data.steer` is buffered while the
  preceding assistant turn still has `tool_use` blocks without their `tool_result`, and appended AFTER those results
  in the same user message (Bedrock needs tool results first). Text is framed as
  `"[Steer from the user while you were working] <text>"`. Test: steer between `tool_call` and `tool_result` seqs.
- Marking taken: `_model_step` records `seen_seq = session.next_seq - 1` before the call; `_apply_turn` (same
  transaction) sets `data["taken_turn"]=n` on steer entries with `seq <= seen_seq` and publishes `steer_taken`.
  Entries are small; this is an in-place edit of the entry in the session list.
- Page: steer entries render as a chip `You (steer)` with state `queued` -> `taken at step n`. Composer stays enabled
  while running; send button label becomes `Steer`. Compaction (`_summary_text`) already lists user messages.
- Limits: counts as no turn. Max 5 untaken steers per session (`ValidationError`), 2000 chars each.

## C. Lead, workers, reviewer

### C1. Shape: each agent is a normal `Session`
Reuse store, runner, loop, gate, approvals, audit unchanged. New optional field on `Session` (additive, defaults None,
`ml_engine/contracts/agent.py`; old sessions load):
```
class TeamInfo(_Strict):
    role: Literal["lead","worker","reviewer"]
    lead_id: str                     # = own id for the lead
    label: str                       # "A: Claude", "B: Nova", "Reviewer"
    model_id: str
    brief: str = ""                  # worker/reviewer task, <=1000 chars
    children: list[str] = []         # lead only
    reviews: list[str] = []          # reviewer only: worker session ids it checks
    report: dict | None = None       # worker/reviewer final structured report
Session.team: TeamInfo | None = None
```
`SUPPORTED_VERSIONS`/`SCHEMA_VERSION` unchanged (additive). Worker sessions are listed under the owner index, so
`list_sessions` must hide `team.role != "lead"` (add `team_role` to `SessionSummary`, default None; filter in `_list`).

### C2. New tools (agent registry only; `backend/agent/tools_team.py`, `register(registry, services)`)
| tool | class | who | does |
|---|---|---|---|
| `start_workers` | MUTATING, `changes_config=True` (approval in Supervised, none in Autopilot) | lead | args `{workers:[{label, brief, model_family}]}`, 2..`agent_team_max_workers` (3). Spawns children, kicks runner, returns ids immediately. |
| `get_worker_reports` | READ | lead | non-blocking status of children; sets lead to wait (below) |
| `submit_report` | control | worker | `{summary, claims:[{id,text,call_ids[]}]}` ends the worker |
| `start_review` | MUTATING, `changes_config=True` | lead | spawns the reviewer for finished workers |
| `get_review_evidence` | READ | reviewer | `{agent_id, call_id}` -> enveloped stored result (via `store.get_result`, `results.py` envelope) |
| `submit_review` | control | reviewer | `{verdicts:[{claim_id, verdict: supported|unsupported|contradicted, evidence_call_id}]}` |
Names are agent tool names, not MCP. The MCP tool list (`mcp_server`) and `tests/fixtures/pre_agent_surface.json`
(pre-agent routes + MCP tools) are NOT touched: the SSE route is an `/agent/...` route added after existing ones
(`test_agent_routes_are_added_after_the_existing_ones`). Check at slice 1: a test that registry names do not appear in
the MCP list. Unavoidable change: none. (Owner note: the fixture already has an uncommitted +1 line from earlier work.)
`ToolRegistry.definitions(allow=...)` gets an optional allow-list; lead sees team tools only when `agent_team_enabled`.
Tool-list size: team tools add ~6 descriptions; keep them under 40 words each (16k-token list is a known cost).

### C3. Spawn: `backend/agent/team.py` (`TeamService`)
`spawn(lead_id, role, label, brief, model_family)`:
1. Pick model id from `agent_team_model_ids` (setting, comma list, e.g. one per family) by family; unknown -> `ValidationError`.
2. `SessionStore.create(Session(... owner=lead.owner, goal=brief, plan=Plan(steps=[brief steps], accepted_at=now),
   mode=lead.mode, autopilot=lead.autopilot, limits=remaining(lead), experiment_ids=lead.experiment_ids,
   datasets=lead.datasets, team=TeamInfo(...)))`. Pre-set plan skips planning (gate rule 1 needs `plan_accepted`).
3. In ONE `store.transaction(lead_id)`: append id to `lead.team.children`, add transcript `status` entry
   `{"agent_spawned": child_id, "label":…}`.
4. `runner.kick(child_id)`. The runner pool is shared (4 threads): lead + 3 workers fits; reviewer waits for a free
   thread (`kick` queues in the pool). The lead must not hold a thread while waiting (C4).
The child loop needs its own client: `ConverseClientPool.get(model_id)` in `wiring.py`; `AgentLoop` picks
`pool.get(session.team.model_id or default)` in `_model_step`. Worker tool allow-list = lead's minus team tools
(no recursion), plus `submit_report`. Ownership guard (`experiment linked to its session`) works per child; a worker's new
experiments are merged into the lead's `experiment_ids` on report.

### C4. Lead waits without a thread
`get_worker_reports` with unfinished children returns `{"pending":[…]}` and the lead enters `WAITING_FOR_JOB` with an
`AwaitedJob(kind="worker", execution_id=child_id)` (existing mechanism, `jobs.py` `observe_jobs`/`apply_observations`
gets a `worker` branch that reads the child's status from the store, no AWS). Wake-up: loop end-of-run in a child
(`run()` finally block) calls `team.on_child_pause(child)`; if all children are terminal or `waiting_for_user`,
`runner.kick(lead_id)`. The 15 s watcher (`watcher.py`) is the backup.
A child pausing in `waiting_for_approval` does not wake the lead (the user must act).

### C5. Shared limits (thread-safe)
- Source of truth: the LEAD's `counters`/`limits` (user-visible caps stay 40 turns, 60 tools, 10 costly, 2 h, 10 USD for the TEAM).
- Child `limits` = copy of lead's, but the child loop also calls `team.pool_stop(child)` in `_limit_stop` and before
  each model call; `pool_stop` reads the lead counters (one `store.load`, no lock) and returns the same `LimitStop`.
- Accounting after each child transaction (never inside it): `team.charge(lead_id, turns=1, tokens=(i,o), tool_calls=k)`
  = `with store.transaction(lead_id) as L: L.counters.… += …`. Lock order rule: child transaction ends first, then
  lead transaction; no code holds the lead lock while loading a child. Same RLock per id gives atomic adds.
- Costly spend is strict: before executing an approved costly call, `team.reserve(lead_id, call_id, estimate_usd)` inside a lead
  transaction: fail if `projected_spend(spent + reserved, estimate) > max_estimated_spend_usd` or
  `costly_tool_calls + reserved_calls + 1 > max_costly_tool_calls` -> `LIMIT_REACHED` (`_costly_cap_error`), never executed.
  Reservation = `lead.team.reservations[call_id]=estimate` (additive dict), converted to spend on completion, released on failure.
  Estimates come from `estimate.py` (live price source; no price constants anywhere).
- Active time: lead's clock only (wall time of the team), not summed per child.
- Turns/tool-calls pre-check can overshoot by at most (workers-1) because the check precedes the charge; stated, acceptable;
  spend and costly counts cannot overshoot.
- Autopilot: `GateInput.session_spend_usd` for a child = lead's spend + reservations; `autopilot_max_spend_usd` = lead's grant.

### C6. Approvals per agent
Approvals stay in the session of the agent that asked (`ApprovalRequest`, 15 min expiry, `args_hash`, script code + hash for
free-form: all unchanged). `SessionView.team` (D) lists each lane's `pending_approvals` with `agent_id`/`label`.
`POST /agent/sessions/{lead}/approvals/{aid}` and `/approvals/batch` accept optional `agent_id` (child id); service checks
`child.team.lead_id == lead_id`, same owner, then calls the existing `decide_approval` on the child. Cancel on the lead cancels
children (`team.cancel_all`, `stop_jobs` flag passed through). Free-form always approval, in every mode, per child.

### C7. Reviewer independence
- Separate session, `team.role="reviewer"`, tool allow-list: READ tools + `get_review_evidence` + `submit_review` only.
- Context: `team.build_claims_packet(worker)` (code, not model) = worker `report.claims` + for each cited `call_id` the
  stored, enveloped tool result summary (via `store.get_result` + results envelope). It excludes the worker's `assistant_text`,
  plan and reasoning. Reviewer goal text = packet; `get_review_evidence` only serves call ids of the packet.
- Rules enforced in `submit_review`: reviewer id not in any `children` with role worker; `evidence_call_id` must be a tool call
  of the reviewed worker with state done; verdict `supported` needs evidence. Model family differs from every author when
  `agent_team_model_ids` has another family; otherwise same model with fresh context and flag `same_model: true` shown in UI.
- Numbers: before the reviewer, `team.check_numbers(worker)` runs `verify_narration` against the worker's `NumberLedger`;
  unverified numbers go into the packet as `programmatic: unverified`. The model never invents a verified number.
- Lead's `_session_results` also reads children's ledger-source results (read-only), so the lead's `final_answer` numbers verify against
  worker engine results. Unsupported/contradicted claims appear in `final_answer.notes`.

## D. Page data and UI

`SessionView.team: TeamView | None` (additive; `view.py` `build_view`, still pure):
```
TeamView { lanes: [Lane], review: {state: none|running|done, same_model: bool, verdicts:[{claim_id,verdict,text}]} }
Lane { agent_id, role, label, model_id, status: SessionStatus, stage: str,        # stage = activity.phase / current StageView.name
       detail: str, turns: int, spend_usd: float, pending_approvals: [ApprovalView], last_seq: int, report_summary: str|None }
```
Built by `service._view` from lead + children (`store.load` each; children <= 4). `last_seq` per lane lets the client request
transcripts per lane: `GET /agent/sessions/{lead}?agent=<id>&after_seq=N` (same handler, child id checked against lead).
UI (`assistant.js`, `assistant.css`, no HTML assignment, `el()` helper): lane strip above the transcript, one card per agent
(label, model, status dot, stage, turns/spend), click selects which transcript is shown; default = lead. Approval cards are
rendered from all lanes with the lane label. Live preview per lane (`agent` field in events). Review panel under the strip.
`TERMINAL` check for polling: team is terminal only when lead is terminal and no child is running.
`test_web_ui_assets.py::test_only_defined_agent_routes_are_called` must list the new `/events` route (it comes from `routes()`).

## E. Implementation slices (each ends with tests + `ruff check .`; run only the named test files)

1. Steering (B). Files: `service.py` (`steer`), `routes/agent.py`, `context.py`, `loop.py` (`_model_step`, `_apply_turn`),
   `assistant.js/css`. Tests: `tests/agent/test_steer.py` (steer while running, between tool_call/tool_result, taken marker,
   no epoch bump, limit of 5), extend `test_prompts_context.py`, `test_agent_routes.py`. Risk: message ordering rejected by Bedrock.
2. Streaming (A). Files: `converse.py`, `live.py`, `store.py` (`on_commit`), `wiring.py`, `config.py` (`agent_stream`,
   `agent_stream_max_clients`), `routes/agent.py` (`/events`), `assistant.js`, IAM json. Tests: `test_converse_stream.py`
   (fake boto stream: text, tool JSON in pieces, retry after delta emits discard, metadata usage), `test_live_bus.py`
   (ordering, ring buffer, threads), route test with a fake bus, extend `test_converse_fixtures.py`. Risks: scrubber split URI;
   SSE through proxy buffering; thread use. A5 passed for a short reply; test a tool-use turn early in this slice.
3. Team core (C1-C5). Files: `ml_engine/contracts/agent.py`, `team.py`, `tools_team.py`, `tools.py` (allow-list), `loop.py`
   (client pool, `pool_stop`, `charge`, `reserve`, `on_child_pause`), `jobs.py` (worker branch), `service.py` (`cancel_all`,
   `decide_approval(agent_id)`), `wiring.py`, `config.py` (`agent_team_enabled` default False, `agent_team_max_workers`,
   `agent_team_model_ids`), `store.py` (summary `team_role`). Tests: `test_team_spawn.py`, `test_team_budget.py` (N threads
   reserving against a cap never exceed it; lock order), `test_team_approvals.py`, extend `test_agent_boundaries.py`
   (no `os.environ`, no new storage paths: any new path goes in `ml_engine/io/layout.py`; none planned). Risk: deadlock
   (lock order), runner starvation (pool 4), S3 write amplification on the lead (one write per child turn).
4. Reviewer (C7). Files: `team.py` (`build_claims_packet`, `check_numbers`), `tools_team.py`, `context.py` (lead results from
   children). Tests: `test_team_review.py` (reviewer never receives worker text, independence checks, unverified number flagged).
5. Page (D) + live lanes. Files: `view.py`, `service.py` (`_view`), `assistant.js/css`, `routes/agent.py` (`agent` query).
   Tests: `test_view_team.py`, `test_web_ui_assets.py`.
6. Prompts + docs. `prompts.py` (`SYSTEM_PROMPT_VERSION` bump; lead/worker/reviewer sections; tests pin version in
   `test_prompts_context.py`), `AGENTS.md`, `infra/server/README.md`. Inherited files touched additively only; then
   `.venv\Scripts\python scripts\inherited_manifest.py --write`. Deploy: `git pull` + `docker compose up -d --build`;
   `ML_FACTORY_AGENT_TEAM_ENABLED=true` and model ids in `.env.docker`; IAM policy update applied before turning streaming on.

Cross-cutting risks: (1) single-process assumption (bus, locks) holds only with one replica; (2) the user pays for N model streams in
parallel: turns are shared but tokens per turn are not capped per lane, so keep `agent_team_max_workers`=3; (3) model-turn cost
is not in `estimated_spend_usd` today; budgets must come from live prices (Price List/Cost Explorer), not constants, per owner rule;
(4) reviewer on the same model family is weaker; shown as `same_model`.
Not checked: tool-use and long-reply streaming (A5 covered one short reply only), Bedrock rule about text before `toolResult` (inferred), `jobs.py`/`watcher.py` internals,
`results.py` envelope API, mcp_server tool list contents.
