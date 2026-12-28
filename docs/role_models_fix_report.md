# Role models: fixes after review

Nothing committed, pushed or deployed. `tests/fixtures/pre_agent_surface.json` untouched.

## Files changed
- `backend/config.py`: removed the `_role_model_problems()` call in `_team_problems` (the one in `_agent_problems` stays). The message now appears once.
- `backend/agent/team.py`: lead `TeamInfo.model_id` falls back to `lead.model_id or settings.lead_model_id or default_model_id`.
- `backend/agent/prompts.py`: `_team_section` and `system_prompt` accept `session=None`; no change when a session exists.
- `infra/server/README.md`, `infra/server/ml-factory.env.example`: the lead model setting applies to every agent session (also without a team). Workers, reviewer and critic never use it.
- `tests/agent/test_activity.py`: the stage test now lists the team tools (`start_workers`, `start_review`, `start_critic`, `submit_report`, `submit_review`, `submit_critique`, `get_worker_reports`, `get_review_evidence`, `get_critic_evidence`) as unstaged control tools beside the old three.
- `tests/agent/test_team_role_models.py`: 6 new tests (12 in the file now):
  - worker never gets the lead model (`ConverseClientPool.get` and `loop._client_for`);
  - whitespace-only settings count as empty (3 params);
  - bad id with teams on is reported once;
  - approval cards and stored `same_model` / `critic_same_model` with reviewer and critic overrides.

Line endings kept (CRLF, except `test_activity.py`, which was already LF).

## Results
- `pytest tests/agent -o addopts=""`: 584 passed, 0 failed.
- `ruff check .`: all checks passed.
- Only targeted runs, one process at a time (low host memory).

## Not verified
- Full suite outside `tests/agent` not run.
- No real Bedrock call, IAM check or browser check.
- Finding 2 (lead `TeamInfo` fallback) has no direct test: a team cannot start before a lead model turn in the test harness.
- `tests/test_config_and_pricing.py` collected 0 tests; no other config test file was run.
