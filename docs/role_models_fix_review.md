# Review: role-model fixes

Scope: report only. No source file changed. Nothing committed.
Read: `docs/role_models_review.md`, `docs/role_models_fix_report.md`, and the code listed in each check.

## Commands I ran
- `pytest tests/agent/test_team_role_models.py -o addopts=""`: 12 passed.
- `pytest tests/agent/test_activity.py -o addopts=""`: 9 passed.
- `ruff check .`: all checks passed.

## Findings, most severe first
No must-fix item.

### 1. Low: finding 2 fix has no test
`backend/agent/team.py:752-756` now reads `lead.model_id or lead_model_id or default_model_id`. The code is right. No test reaches this line (the report says so). The test `test_critic_counts_the_configured_lead_before_its_first_turn` covers the critic path at `team.py:917`, not this one.

### 2. Low: stale docstring
`backend/agent/prompts.py:121` says `session` "is unused". It is now used (`_team_section`, line 104). Comment only.

### 3. Low: the new "reported once" test is a narrow check
`tests/agent/test_team_role_models.py` (`test_bad_role_id_with_teams_enabled_is_reported_once`) counts messages containing `LEAD_MODEL_ID`. It would fail with the old double call, so it checks real behavior. It covers the lead id only, not the worker, reviewer or critic ids. All four share one function, so the risk is small. I did not revert the fix to see it fail.

### 4. Info: `test_activity.py` is still LF
The file was LF before. Git warns that it will turn it into CRLF on the next touch. Not a problem for the fix.

## Checks
| Check | Result |
|---|---|
| Duplicate message gone | Yes. `_role_model_problems` is defined at `backend/config.py:339` and called once, at `:379` in `_agent_problems`. |
| Duplicate tested | Yes, finding 3. |
| Lead `TeamInfo` fallback | Yes, `team.py:752-756`. Untested, finding 1. |
| Docs note | Yes. `infra/server/README.md:137` says the lead setting applies to every agent session and that workers, reviewer and critic never use it. This matches `wiring.py` as read in the first review. I did not recheck the env example comment text beyond the setting at line 74. |
| New tests assert real behavior | Yes. The pool/loop test checks real client objects and the loop's `_client_for`. The blank test checks parsed settings and the chosen client. The card test checks stored `same_model` flags and the final status. None are tautologies. |
| `prompts.py` None guard | Safe. `session.team if session is not None else None` (`:104`). With a session, the result is the same as before. With `None`, the team is `None`, so only the lead hint can show, and only when `start_workers` is in the registry. |
| `test_activity` change hides real unstaged tools | No. It is still an exact set equality: `unstaged == control | team`. A new unstaged tool, or a missing team tool, fails the test. The 9 team names match the tools the first review listed, plus the evidence and submit tools. The cost: a team tool can no longer be added to a stage silently, because the test then fails. That is the intended strictness. |

## Not verified
- I did not revert any fix to confirm that its test fails first.
- No real Bedrock call, IAM check or browser check.
- Full suite outside `tests/agent` not run. Other test files in `tests/agent` not run by me (the report says 584 passed).
- I did not read the whole env example, only the lead setting.
- Line endings of `test_team_role_models.py` and the other touched files not checked.