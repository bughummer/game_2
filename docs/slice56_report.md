# Slices 5-6 report: team routes, page lanes, prompts, docs

Nothing was committed or pushed. `pre_agent_surface.json` and the MCP tool list were not touched (the +1 line in the fixture predates this work).

## Files changed

- Routes `backend/api/routes/agent.py`: `agent_id` in the body of approvals and batch; `agent_id` in the query of resume; `?agent=<id>` on `GET /agent/sessions/{lead}`. A bad `agent_id` (not text, over 128 characters) is a 400.
- `backend/agent/service.py`: `get_session(..., agent_id=)` reads a member's lane after `_agent_target` checks the lead's owner, that the lead lists the member, and that the member names the lead and has the same owner (wrong lead 404, wrong owner 403).
- `backend/agent/live.py`, `loop.py`: a member's draft text and commits go to the lead's ring tagged `agent=<member id>` (the lead's own events stay untagged or `"lead"`). The SSE stream ends only on the lead's own terminal commit.
- `backend/agent/view.py`: `TeamView` gains `spend_usd`, `limit_usd`, `wake_pending`, `finished` (lead and every member finished); `LaneView` gains `spend_usd` (the member's own priced costly steps); review verdicts carry the worker label and claim text.
- Page: `backend/api/ui/assistant.js`, `assistant.css`.
- Prompts `backend/agent/prompts.py`: lead, worker and reviewer sections; `SYSTEM_PROMPT_VERSION` is `"2"`; `tests/agent/test_prompts_context.py` pin updated. The text uses the role name only, no user data.
- Docs: `infra/server/ml-factory.env.example` (agent, stream and team settings; there is no other `.env.docker` template in the repo, compose copies this file), `infra/server/README.md` ("Live team"), `AGENTS.md` (one bullet under Known gaps; owner decisions untouched).
- Tests: new `tests/agent/test_team_routes.py` (7); added to `test_team_misc.py` (1) and `test_web_ui_assets.py` (1). `tests/inherited_manifest.json` rewritten with `--write`.

## Page behaviour (written, not seen in a browser)
- Lane strip above the transcript, one card per agent: label, role, model, status dot, status and stage, turns, spend (from `TeamView`, never the model), approval count, one-line draft hint. Team spend and its cap show once, as the shared cap.
- Clicking a card selects whose transcript shows (the lead by default); a member's transcript is read with `?agent=` and its own `after_seq`. A note says messages still go to the lead.
- Approval cards of every lane appear in the one approvals panel, marked "from <label>", and are decided through the lead (`agent_id`). "Approve the N shown" posts one batch per lane.
- Draft previews are kept per lane (key `lead` or the member id); a draft for a lane that is not shown appears on its card.
- Review panel: state, a warning when `same_model`, and a verdict table (worker, claim text, verdict).
- "Waiting for you: the workers finished." with a Continue button when `team.wake_pending` (auto wake off); it posts the normal resume.
- Polling and the stream stop only when the lead and every member are finished.
- Only text nodes and `el()` are used; no HTML assignment (the existing scan test passes, plus a new one for the lane code). `esprima` parses `assistant.js` (installed to a temp folder, not the venv).

## Tests run (offline, targeted; full suite not run)
- 323 tests passed in one run: the six `test_team_*.py` files, `test_settings`, `test_container_wiring`, `test_agent_routes`, `test_web_ui_assets`, `test_contracts_store`, `test_agent_boundaries`, `test_service`, `test_modes_limits`, `test_cancel_jobs`, `test_approvals`, `test_loop`, `test_loop_gating`, `test_policy_rules`, `test_prompts_context`, `test_steer`, `test_live_loop`, `test_converse_stream`, `test_smoke_path`, `test_context_compaction`, `tests/test_inherited_manifest.py`, `tests/mcp/test_mcp_server.py`.
- Route tests: lane transcript, wrong lead (404), unknown member (404), wrong owner (403), over-long id (400), approval, batch and resume with `agent_id` (success, wrong lead, wrong owner, nothing decided on refusal), member drafts and commits tagged on the lead's ring and absent from the member's own, stream not ended by a member's terminal commit.
- `ruff check .`: all checks passed. `ruff format --check` clean for every file I touched. Three older files (`audit.py`, `jobs.py`, `results.py`) are unformatted and were left alone; new and edited files are CRLF.

## Crash recovery (item 5)
Not done, on purpose. A member left `running` by a crashed process is not restarted on its own, and its lead keeps waiting. The owner can resume it: `POST /api/agent/sessions/<lead>/resume?agent_id=<member>` (tested), or cancel the lead (which cancels every member). The page has no per-member Resume button yet. Stated in the README and AGENTS.md.

## What the owner must try in the browser
1. Enable teams (`ML_FACTORY_AGENT_TEAM_ENABLED=true`, model ids, IAM ARNs), ask for a goal with two or three parts, and approve the start card (it shows count, labels, model ids).
2. See the lane strip appear, cards updating, a draft hint on each card, and a click switching the transcript and back to the lead.
3. Approve a worker's paid-step card from the lead page; check it is marked with its lane label.
4. When the workers stop, see "Waiting for you" and Continue; approve the review card; check the review panel and the final answer notes.
5. Reload mid-run; cancel the lead and see all lanes cancel; try with streaming off (`ML_FACTORY_AGENT_STREAM=false`) to see polling alone work.

## Unverified
- Nothing ran in a browser or against a live SSE connection; no JavaScript runtime was available (esprima syntax check only). Lane re-rendering, draft placement when switching lanes and the Continue flow are untested beyond text scans.
- The lane card draft hint and the draft node in a selected lane were not seen working with real stream timing.
- No real multi-agent Bedrock run; IAM ARNs for extra model families are documented, not applied.
- A member's spend on its card counts only calls that were priced when reserved; model-turn cost is still not in any spend number.
- `Session.team` rollback risk and the per-member recovery gap are unchanged from `docs/slice34_report.md`.
