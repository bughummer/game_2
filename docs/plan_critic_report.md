# Plan critic report

Nothing was committed, pushed or deployed. Behind `agent_team_enabled`, `agent_team_critic` and the new `agent_team_plan_critic` (default false). Unlike the end-stage critic, this one can hold a start until the owner approves.

## How it works (as built)
1. The lead calls `start_workers`. New optional field `plan` (`PlanArg`: `goal`, `leakage`, `split`, `metric`, `baseline`, `comparison`, each at most 300 chars, goal 500).
2. In `loop._decide_next`, before the limit checks (so nothing is counted twice), `_plan_critic_gate` asks `TeamService.plan_critic_step`. With the setting on, no workers yet and no earlier `start_plan_critic` call, the engine queues ONE `start_plan_critic {for_call_id}` call in front of the open `start_workers` call (`_queue_call(front=True)`). It is a Mutating tool with no card (no spend, advisory), runs through the normal gate, limits and audit.
3. `TeamService.spawn_plan_critic` builds the packet by code, creates a critic child (`role=critic`, `critic_stage=plan`, label "Plan critic", model from `critic_model_id` or the existing family pick, Supervised, allow-list = `get_critic_evidence` + `submit_critique`), attaches it to the lead (in `children`, so it has a lane, is cancelled with the lead and shares the ledger) and kicks it. `lead.team.plan_critic_state` = running. The lead team record is created here when the lead had none.
4. While the critic runs, the lead's open `start_workers` call waits (`WAITING_FOR_JOB`, "Waiting for the plan critic."). When the critic ends, `_merge_into_lead` stores `plan_critique` and sets `plan_critic_state` done or failed. `_maybe_wake` restarts the lead by itself (no Continue click, no extra transcript entry between the tool use and its result) because a `start_workers` call is open. A critic that stopped without an answer is marked failed at the next step.
5. The approval view of `start_workers` now carries `review.plan_critic` (state, items, strongest objection, would_change_pick, same_model, `held`, note).
   - All items ok or no_evidence: the normal card, with the result shown.
   - Any `concern` (and no earlier declined start): `held` is true. The page shows a "Critic objects" block. The card needs the owner in every mode, Autopilot included (`start_workers` is already `team_start`, so policy needed no change; the test runs it in Autopilot).
   - Critic failed or never started: `held` false, note "The plan critic did not finish, so nothing was held."
6. Owner approves: workers start as before. Owner rejects a held card: the rejection result tells the lead the plan critic objected and to revise (`PLAN_DECLINED_TEXT`, used by the service on reject and by the loop). The critic does not run again (once per team); the revised plan's card is a normal card and shows the earlier result with `held` false (a revised plan is not re-judged, see limits).
7. Packet (`critic.plan_checklist`, `TeamService.build_plan_packet`). Checklist: `leakage_risk`, `split`, `metric`, `baseline_planned`, `fair_comparison`. Evidence per item: the lead's plan field for it (call id `plan_statement`), the lead's leakage findings (`leakage_risk`), the lead's latest `get_eda_summary` view (`leakage_risk`, `split`), and the worker briefs (`plan_briefs`, `fair_comparison`). An item with none reads `no evidence` and `submit_critique` only accepts `no_evidence` for it. Everything goes through `scrub_sensitive` with an empty context (URIs become `[redacted-uri]`, access keys and secrets are redacted). Not in it: rows, URIs, credentials, any lead or worker reasoning text. Numbers are never judged: no number check runs for this stage.
8. `submit_critique` is stage-aware: a plan critic must answer exactly the five plan items, and end-stage items are refused for it (and the reverse).
9. Ledger and limits: the plan critic is a team member with the shared ledger (`ledger_for_new`), so its turns, tokens and tool calls count in the team caps; the queued `start_plan_critic` call counts as one lead tool call.

## Where the code forced a change
- The plan critic id is also in `lead.team.children` (lanes, cancel, `agent_id` routes). Because the old code read "children not empty" as "has workers", I added `TeamService.has_workers` (children other than `plan_critic_id`) and used it in the plan check, `lead_pause_decision`, `final_gate`, `_check_can_review`, `_check_can_critic` and `critic_notes`. Without it a lead that answered after a declined plan would have been sent to the review and end critic with no workers.
- `CritiqueItemName` gained `leakage_risk` and `baseline_planned` (additive).
- `start_plan_critic` is visible to the lead model (as `start_critic` is); its description says not to call it, and the handler refuses a `for_call_id` that is not an open `start_workers` call of the session.
- The worker card stays an ordinary approval (`team_start`); "Critic objects" is the page's rendering of `review.plan_critic.held`, not a new approval kind.

## Files changed
New: `tests/agent/test_team_plan_critic.py`, `docs/plan_critic_report.md`.
Edited: `backend/config.py` (`agent_team_plan_critic`), `ml_engine/contracts/agent.py` (additive: two item names, `TeamInfo.critic_stage`, `plan_critic_state`, `plan_critic_id`, `plan_critic_same_model`, `plan_critique`), `backend/agent/critic.py`, `team.py`, `tools_team.py`, `loop.py`, `service.py`, `view.py` (`TeamView.plan_critic`), `prompts.py` (lead text, plan critic role text; `SYSTEM_PROMPT_VERSION` unchanged), `backend/api/ui/assistant.js` (plan critic panel, "Critic objects" block; critic panel code shared), `infra/server/ml-factory.env.example`, `infra/server/README.md`. Tests edited: `tests/agent/test_activity.py` (new tool in the expected team set), `tests/agent/test_team_critic.py` (the JS cache-clear count now reads the shared panel code). `tests/inherited_manifest.json` re-recorded with the script (`git status` showed no change to it). `tests/fixtures/pre_agent_surface.json` was modified before this work and not touched. Files are CRLF. No new route, no new artifact path, no new HTML sink (all page values go in as text).

## Settings
`ML_FACTORY_AGENT_TEAM_PLAN_CRITIC` (default false). Effective only when teams are on and `ML_FACTORY_AGENT_TEAM_CRITIC` is true (`TeamSettings.plan_critic`). Documented in the env example and the README team section.

## Tests (offline, targeted)
- New `tests/agent/test_team_plan_critic.py`: 11 pass. Off keeps the old card and tool list; setting dependency; all-ok gives a normal card, one run, a lane; a concern holds the start in Autopilot with nothing started; approve-anyway starts workers; decline tells the lead and a revised plan does not rerun the critic; a failed critic does not block; packet has no URI, key or brief secrets and shows no_evidence for empty plan fields; plan critic cannot start agents and its turns are in the ledger; end-stage items refused; setting, env and README.
- One process: `tests/agent` (whole folder), `tests/backend/test_config_and_pricing.py`, `tests/test_inherited_manifest.py`: all pass (623 tests). `ruff check .`: clean. `ruff format` run on the touched source files.
- esprima installed in a temp folder: `assistant.js` parses and the page checks in `test_team_critic.py` pass with it.
- Not run: the full suite, `tests/mcp` (not in this run; it passed in the earlier critic run and no tool list or route changed).

## Not verified
- Real Bedrock: no plan critic run on a real model. The two critic tools' schemas are unchanged apart from two extra item names in the enum; that enum was not sent to Bedrock.
- Browser: the plan critic panel and the "Critic objects" block were never seen. Only a JS parse check.
- The threaded runner with the plan critic (tests use the inline runner). The wake race is covered by the same lock reasoning as the review wake, not by a test.
- The model's real use of the `plan` field is unknown; an omitted field reads `no_evidence`, which never holds a plan by itself.

## Limits
- Once per team: after a decline the revised plan is not re-judged and its card has `held` false. The owner still approves that card.
- Only concerns hold. `no_evidence` never holds.
- The critic's notes are not number-checked; they are shown as untrusted text.
- A critic that is stuck running keeps the lead waiting until it stops; there is no separate timeout beyond the session limits (a critic limit stop is marked failed on the next step and the card shows it).
- A session with a plan critic holds new `team` fields; the rollback rule in `infra/server/README.md` applies (turn teams off and finish or cancel team sessions first).

## Try it in a browser
1. Set `ML_FACTORY_AGENT_TEAM_ENABLED=true`, `ML_FACTORY_AGENT_TEAM_CRITIC=true`, `ML_FACTORY_AGENT_TEAM_PLAN_CRITIC=true`, restart.
2. Ask for a goal with two parts, leave the split or baseline vague. The lead's worker card appears after a short wait; read the "Plan critic" panel.
3. With a concern the card shows "Critic objects". Reject it to see the lead revise, or approve to start the workers. Try it in Autopilot too.
