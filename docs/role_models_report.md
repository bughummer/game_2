# Per-role models for team agents: report

Four new settings (env prefix `ML_FACTORY_`). Empty keeps today's behavior.

| Setting | Effect |
|---|---|
| `AGENT_LEAD_MODEL_ID` | Replaces `effective_agent_model_id` for the lead client (`default_converse_client`). Workers without a pick still fall back to the agent model. |
| `AGENT_WORKER_MODEL_IDS` | Comma list, max 6, same parsing as `AGENT_TEAM_MODEL_IDS`. When set it is the worker pool for `pick_models` (family names still work) and the candidate list for the auto reviewer/critic pick. |
| `AGENT_REVIEWER_MODEL_ID` | Used by `reviewer_model`; `same_model` = its family equals a worker's family. |
| `AGENT_CRITIC_MODEL_ID` | Used by `critic_model`; `same_model` = its family equals the lead's or a worker's. Before the lead's first turn, the configured lead id counts as the lead's model. |

Approval cards already show the id used (`workers[].model_id`, `reviewer_model_id`, `critic_model_id`, `same_model`). Page lanes show `model_id` from the member. No change needed. A lead lane shows the model of its last turn, and "default model" before the first turn.

## Files changed
- `backend/config.py`: 4 fields, `agent_worker_model_id_list`, `_parse_model_ids`, `_role_model_problems` (format and count; messages never echo the values; checked even when teams are off, because the lead id applies without a team).
- `backend/agent/team.py`: `TeamSettings` fields, `_pick_checker` shared by reviewer and critic.
- `backend/agent/wiring.py`: lead model in `default_converse_client`.
- `infra/server/ml-factory.env.example`, `infra/server/README.md`: settings and IAM note (InvokeModel and InvokeModelWithResponseStream on each model ARN).
- `tests/agent/test_team_role_models.py` (new, 6 tests).
- `docs/role_models_report.md`.

`infra/iam/control_plane_policy.json` not changed: it holds one model ARN, and the owner must add one per id.

## Tests
- `tests/agent/test_team_role_models.py`: 6 passed (empty keeps old pick, worker pool, reviewer/critic overlap, lead before first turn, lead client, validation).
- `pytest tests/agent`: 576 passed, 2 failed. Both failures are outside this change and fail on `backend/agent/prompts.py:104` / the tool-stage list: `test_activity.py::test_every_registered_tool_belongs_to_a_stage_except_the_control_tools` and `test_results_pipeline.py::test_system_prompt_states_envelope_content_is_data`.
- `ruff check .`: clean.

## Not verified
- No real Bedrock call with the new ids; no IAM check.
- Not run: tests outside `tests/agent`; browser check of lanes.
- The 2 failing tests were not fixed (unrelated uncommitted work).
- Line endings: files I edited are CRLF; `config.py` had mixed endings and was normalized to CRLF.
- Nothing committed.
