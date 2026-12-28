# Review: per-role model settings

Scope: report only. No source file changed. Nothing committed.
Checked: `docs/role_models_report.md`, `backend/config.py`, `backend/agent/team.py`, `backend/agent/wiring.py`, `backend/agent/loop.py` (client pick), `tests/agent/test_team_role_models.py`, `infra/server/ml-factory.env.example`, `infra/server/README.md`, `infra/iam/control_plane_policy.json`.

## Commands I ran
- `pytest tests/agent/test_team_role_models.py -q`: 6 passed.
- `ruff check .`: all checks passed.
- `pytest tests/agent/test_activity.py tests/agent/test_results_pipeline.py -q`: the same 2 failures as the report.
- A small Python check of `Settings.problems()` (see finding 1).

## Findings, most severe first

### 1. Medium: duplicate validation message when teams are on
`backend/config.py:326` (inside `_team_problems`) and `backend/config.py:380` (in `_agent_problems`) both call `_role_model_problems()`. `_agent_problems` already calls `_team_problems` at line 379. With `agent_team_enabled=True` and a bad worker id I got the same message twice. With teams off, once. Not harmful, but noisy at startup. Fix: delete the call at line 326 (line 380 covers both cases, as the report says it should).

### 2. Low: lead model shown for the team before its first turn
`backend/agent/team.py:752` sets the lead's `TeamInfo.model_id` to `lead.model_id or default_model_id`. With a lead override it falls back to the agent model, not `agent_lead_model_id`. `critic_model` (line 910-915) reads `lead.team.model_id` first, so the new `lead_model_id` fallback at line 913 is not reached once a team exists. In real use `lead.model_id` is already set by `loop.py:1428` after the first model turn, and a team starts in a later turn, so this should not show. It would show if a team started before any turn recorded a model. Fix if wanted: use `lead.model_id or self.settings.lead_model_id or self.settings.default_model_id` at line 752.

### 3. Low: lead override reaches every session, not only team leads
`backend/agent/wiring.py:80-81`: the lead client is the default client for all sessions, including single sessions without a team. That matches the report ("lead client") and the sentence in the README, but the setting name suggests team use only. Documentation point only. Workers and reviewer go through `ClientPool.get` (`team.py:385-395`, `loop.py:1636`) with their own id, so the override does not leak to them. A worker whose id equals the lead id reuses the lead client, which is correct.

### 4. Low: test gaps
`tests/agent/test_team_role_models.py`:
- Line 61-67 ("lead only") checks `default_converse_client` and `pick_models` fallback. It does not run a worker through `ClientPool` or `_client_for` to prove a worker never gets the lead model.
- No test of the approval card payload (`team.py:835-838`, `:935-938`) with an override, nor of the stored `same_model` / `critic_same_model` flags (`team.py:890`, `:977`). The card shows the same value `reviewer_model` returns, so risk is small, but not asserted.
- No test with teams enabled and a bad id (would have caught finding 1).
- No whitespace-only setting test (`"  "`). The code strips it (`team.py:141-143`, `wiring.py:80`), so behavior looks right; unasserted.
- `test_role_model_ids_are_validated...` line 72 is one long line; ruff passes, so style is accepted here.

### 5. Info: IAM
`infra/iam/control_plane_policy.json` has `InvokeModel` and `InvokeModelWithResponseStream` (that diff comes from the earlier streaming work) but still one model ARN. README line 137 and the env example (lines 73-78) say the owner must add one ARN per listed id. Accurate. A deployment that sets any role id to a new model will fail until the policy is edited. No code checks this.

## Checks against your list
| Check | Result |
|---|---|
| Empty settings keep old behavior | Yes. `TeamSettings.from_settings` falls back to `agent_team_model_id_list` when the worker list is empty (`team.py:132-136`). `_pick_checker` with empty `chosen` is the old loop (`team.py:644-648`). `default_converse_client` passes `None` when empty. Test line 25-33 asserts it. |
| Lead override: lead only | Yes by code (see finding 3). Workers without a pick get `default_model_id` (agent model), as documented. |
| Worker pool and family pick | Yes. `pick_models` uses the pool; family names match inside it (`team.py:577-595`). Duplicates are removed; more than 6 are cut at parse and rejected by validation. |
| Reviewer/critic override and `same_model` | Honest: `model_family(chosen) in families` (`team.py:643`). Critic counts lead plus workers. |
| Validation | Format regex and max 6 (count of unique ids). Messages never echo values; I confirmed one message text. Runs even with teams off (needed for the lead id). Single duplicate issue: finding 1. |
| Approval cards and lanes show model used | Cards use the same function as the spawn (`team.py:835`, `:871`, `:935`, `:955`). Lanes use `team.model_id` (`view.py:296`). Lead lane before first turn: finding 2. |
| Docs/IAM note | Present and accurate (finding 5). |
| Test quality | Meaningful asserts, but see finding 4. |

## The 2 failing tests: not caused by this change
- `test_results_pipeline.py::test_system_prompt_states_envelope_content_is_data`: the test calls `system_prompt(None, ToolRegistry())`. `backend/agent/prompts.py:124` now calls `_team_section(session, ...)`, and `prompts.py:104` does `session.team.role` with `session=None`, giving `AttributeError`. `prompts.py` is part of the earlier team slices (it shows 87 changed lines in `git diff --stat`) and the role-model change touches none of it.
- `test_activity.py::test_every_registered_tool_belongs_to_a_stage_except_the_control_tools` (`:205-212`): the registry now holds team tools (`start_workers`, `start_review`, `start_critic`, `submit_report`, `submit_critique`) from `tools_team.py`, which the test's stage list does not know.
- The role-model change touches only `config.py`, `team.py`, `wiring.py`, docs and one new test file, none of which feeds these two paths. Both failures come from the team feature and exist with or without the role settings. I did not re-run without the change, because `git stash` is forbidden.
- Fix hints (not done): guard `session is not None` at `prompts.py:104`, or pass a session in the test; add the team tool names to the stage map or the control-tool exclusion in the test.

## Not verified
- No real Bedrock call, no IAM check, no browser check of lanes.
- Full suite outside `tests/agent` not run.
- Did not read `view.py` beyond the model fields, or `critic.py`.
- Did not run the two failing tests without the change; the cause is from reading the code.
- Line endings of the touched files not checked.
