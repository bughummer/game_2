# Critic report

Nothing was committed or pushed. Behind `agent_team_enabled`. Advisory only: the critic never blocks, approves or changes anything.

## How it works
1. The lead tries a final answer. When members are done and the review is done or was declined, the engine queues `start_critic` itself (once; `TeamService.final_gate` returns `critic`, `loop._team_final_hold` queues the call). It needs an approval card in every mode (`team_start` flag, as `start_review`). The card shows `critic_model_id` and `same_model`.
2. `TeamService.build_critic_packet` builds the packet by code (`backend/agent/critic.py`). Sources: the scrubbed model views (`untrusted_data.data`) of successful calls of the lead and its workers, re-scrubbed with an empty context (URIs become `[redacted-uri]`). Not in it: storage URIs, rows, credentials, any assistant text, plan, brief or reasoning. The lead's draft text is read by code only (to match model names and to check numbers); the critic never sees it.
3. Fixed checklist, each item fed by named tools (`critic.EXTRACTORS`); no matching call gives `no evidence`:
   - leakage: `get_leakage_findings`, `preflight_check`, `start_training` (unresolved warnings)
   - baseline: `get_comparison` (models named dummy/baseline/naive), `compare_free_form`/`get_free_form_run` (`naive_baseline`)
   - split: `start_training` (mode, folds, scheme, test fraction), `get_comparison` (CV info, test evaluation), `get_holdout_evaluation`, `get_validation`
   - metric: `get_comparison` (problem type, primary metric, direction)
   - fair comparison: `get_comparison` (models, failed, feature counts, CV scheme)
   - unverified numbers: engine check (`verify_narration`) of the lead's draft and the worker claims' stored marks, as call id `engine_number_check`
   Also in the packet: the pick (engine best model per experiment, names the draft mentions) and the reviewed claims with verdicts (workers' words, untrusted).
4. Critic tools: `get_critic_evidence(call_id)` (packet calls only) and `submit_critique`. Code rules: all six items exactly once; `ok`/`concern` need an `evidence_call_id` listed for that item; an item with no engine evidence must be `no_evidence`; `no_evidence` takes no evidence id; note at most 300 chars, `strongest_objection` at most 500, `would_change_pick` yes|no|unsure. Numbers in notes and objection are checked against the lead's and workers' engine results; unverified ones are stored and marked.
5. Model: first configured family that is not the lead's or a worker's, else the default model with `same_model=true`. The critic session is Supervised, no grant, allow-list enforced at execution (only its two tools), cannot start agents. Shared ledger and limits apply as for the reviewer.
6. Result: a `job_update` entry in the lead's transcript (`kind: critic`, delivered once, never between a tool use and its result), and the engine always adds to `final_answer.notes`: each concern, the items with no evidence, the strongest objection (with unverified-number marks), a same-model warning; "did not run (declined)" or "did not finish" when so.
7. Page: "Critic" panel (checklist rows, concern badge, strongest objection, would-change-pick, same_model warning, unverified marks), lane card with role "Critic". No new route; it reads `team.critic` in the polled session view.

## Files changed
New: `backend/agent/critic.py`, `tests/agent/test_team_critic.py`, `docs/critic_report.md`.
Edited (additive): `ml_engine/contracts/agent.py` (`CritiqueItem`, `TeamCritique`, `TeamInfo.role` gains `critic`, `critic_state`, `critic_same_model`, `critique`, `critique_delivered`), `backend/agent/team.py`, `tools_team.py`, `loop.py` (gate, delivery), `view.py` (`CriticView`, `TeamView.critic`), `service.py` (critic hidden from lists), `prompts.py` (lead and critic role text; `SYSTEM_PROMPT_VERSION` unchanged), `backend/config.py`, `backend/api/ui/assistant.js`, `assistant.css`, `infra/server/ml-factory.env.example`, `infra/server/README.md`, `tests/agent/team_support.py` (default `agent_team_critic=False` so older flow tests keep their shape), `tests/inherited_manifest.json` (rewritten with the script). `pre_agent_surface.json` and the MCP list are untouched. No new artifact path.

## Settings
`ML_FACTORY_AGENT_TEAM_CRITIC` (`agent_team_critic`, default true; acts only when teams are on). False: the lead never sees `start_critic`, no critic runs.

## Tests run (offline, targeted; full suite not run)
- `tests/agent/test_team_critic.py`: 20 pass. Cover: queued by code once, card shows model and same_model, card in Autopilot, declined critic stated and not asked again, setting off means none, packet has no URI/worker text/lead reasoning/brief/plan, checklist completeness and evidence rules, evidence tool limited to packet, unverified numbers marked, concerns in final notes though the lead ignored them, critic cannot start agents or run a second time, ledger counts each turn once (critic included), checklist built from engine-shaped results and `no evidence` otherwise, leakage facts, model family choice, settings/env/README, additive contracts, page scan (no HTML sinks, view and page fields agree, no new route), JS parses with esprima.
- 274 tests passed in one run with: the critic file, `test_team_spawn/review/review_fixes/budget/misc/approvals/routes`, `test_settings`, `test_container_wiring`, `test_agent_routes`, `test_web_ui_assets`, `test_contracts_store`, `test_agent_boundaries`, `test_service`, `test_prompts_context`, `test_loop`, `test_loop_gating`, `test_policy_rules`, `test_steer`, `test_live_loop`, `tests/test_inherited_manifest.py`, `tests/mcp/test_mcp_server.py`.
- `ruff check .`: all checks passed. `ruff format` run on files I touched (three other files in `backend/agent` were already unformatted and left alone). Files are CRLF.
- esprima is not in the venv; I installed it into a temp folder for the parse check. The test skips when it is absent.

## Real call
Profile `canvas`, us-east-1, `us.anthropic.claude-sonnet-5`, no temperature, through `BedrockConverseClient.from_settings(model_id=...)` with the real `submit_critique` and `get_critic_evidence` schemas: stop `tool_use`, 1126 in / 272 out, and the returned arguments validate as `SubmitCritiqueArgs` (all six items, `unsure`). Schema accepted by Bedrock. No full critic run on real Bedrock.

## Browser try-out for the owner
1. Set `ML_FACTORY_AGENT_TEAM_ENABLED=true` (critic default on), restart, give a goal with two parts, approve workers, Continue, approve the review card.
2. A second card appears: `start_critic`, showing the critic model and "Same model family as an author". Approve it (also in Autopilot).
3. Watch the lane "Critic". After it ends press Continue. Read the "Critic" panel and the final answer notes (concerns, strongest objection, ⚠ unverified marks).
4. Reject the card once to see "The critic did not run (declined)". Set `ML_FACTORY_AGENT_TEAM_CRITIC=false` to see no card.

## Unverified and limits
- Nothing ran in a browser or against a real multi-agent run. The critic with the threaded runner was not run (the flow tests use the inline runner); the delivery of the critique entry is covered for that case and for a lead waiting.
- Only leads with a team get a critic. A single session with no workers has none.
- Extractors read result fields as the engine contracts name them (`get_comparison`, `start_training`, `preflight_check`, `get_leakage_findings`). Fields cut by a result's size limit give less evidence, never invented facts. "Baseline" is recognised by model names containing dummy/baseline/naive or a free-form `naive_baseline`; the platform has no named baseline model, so many experiments will show the baseline as concern or no evidence.
- "Held-out" is not decided by code: the split item hands the critic the engine's CV/test facts and it judges.
- Call ids that repeat across members would keep the first one (Bedrock ids are unique in practice).
- Critic model turns count in team turns and tokens but, as before, not in spend (no live price source).
- IAM: a critic model of another family needs its ARN in the server role (same as team models).

## DEPLOY
- Pull, rebuild: `docker compose up -d --build`. One optional line in `.env.docker`: `ML_FACTORY_AGENT_TEAM_CRITIC=true` (default). No IAM change beyond the existing team model ARNs.
- Rollback risk (again): `Session` forbids unknown fields. A session with a critic holds new `team` fields (`critic_state`, `critique`, `critique_delivered`, role `critic`), so older code cannot read it. Before rolling back: set `ML_FACTORY_AGENT_TEAM_ENABLED=false` and finish or cancel every team session.
