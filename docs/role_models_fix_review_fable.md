# Independent review: role-model fixes (Fable)

Scope: the five fixes in `docs/role_models_fix_report.md`. Read-only: no source or test file changed, nothing committed, no AWS call. This file is the only file written in the repo. Probe tests ran from a scratch folder outside the repo.

Written before reading `docs/role_models_fix_review.md`. The comparison with that baseline is the last section.

## State of the tree when reviewed

The fix report was written 2026-12-28 09:14. Files it names were changed again afterwards by later work (plan critic, triggers): `backend/agent/prompts.py` 09:40, `tests/agent/test_activity.py` 09:47, `infra/server/README.md` 09:37, `backend/agent/team.py` 10:10, `backend/config.py` 11:28. I reviewed the current working tree, so a finding in those files may come from the later work and not from the fix round. Where I cannot tell, I say so.

## Commands run

| Command | Result |
|---|---|
| `.venv\Scripts\python.exe -m pytest tests/agent -o addopts="" -q` | 624 passed, 0 failed (56.7 s) |
| `pytest tests/agent/test_team_role_models.py tests/agent/test_activity.py tests/agent/test_results_pipeline.py tests/agent/test_prompts_context.py tests/agent/test_team_misc.py tests/agent/test_settings.py tests/backend/test_config_and_pricing.py` | 70 passed |
| `pytest tests/backend/test_config_and_pricing.py tests/backend/test_governance.py tests/backend/test_image_resolver.py tests/backend/test_trigger_slice1.py` | 106 passed |
| `python -m ruff check .` | All checks passed |
| `python -m ruff format --check` on the five Python files | `tests/agent/test_team_role_models.py` would be reformatted, the other four are clean |
| 7 scratch probes (not in the repo) | 7 passed; outputs quoted below |

## Verdict per fix

| Fix | Code correct | Regression found | Test that would fail on revert |
|---|---|---|---|
| 1. Duplicate validation message (`backend/config.py`) | Yes | None | Yes: `test_bad_role_id_with_teams_enabled_is_reported_once` |
| 2. Lead `TeamInfo.model_id` fallback (`backend/agent/team.py:968-974`) | Yes | None | No (finding S2) |
| 3. `system_prompt(session=None)` (`backend/agent/prompts.py:114-119`) | Yes | None | Yes: `tests/agent/test_results_pipeline.py:312` |
| 4. Docs: lead setting reaches every session (`infra/server/README.md:137`, `infra/server/ml-factory.env.example:72-73`) | Text is accurate | README code fences are broken (finding S1) | Not applicable |
| 5. `test_activity.py` stage test | Yes | None | It is the test itself |

No must-fix finding. The five code changes do what the report says.

## Must-fix

None.

## Should-fix

### S1. `infra/server/README.md`: every code fence is broken
`infra/server/README.md:22, 33, 39, 41, 71, 74, 89, 106, 110, 112, 122, 124, 151, 154`. Each fence line now has two backticks, not three.

Evidence: `git show HEAD:infra/server/README.md` has 10 lines that start with three backticks. The working copy has 0 such lines and 14 lines that start with two. `git diff` shows the change on the old lines, for example `-` three backticks + `bash` became `+` two backticks + `bash`.

Effect: the install, health check, ECR push and deploy commands no longer render as code blocks. Behaviour is not affected.

Attribution: the fix round edited this file (line 137), but the file was written again at 09:37, after the fix report. I cannot tell which edit broke the fences. `AGENTS.md` is not affected (2 fence lines in HEAD and in the working copy).

### S2. Fix 2 has no test, and the report's reason for that is wrong
The report says a direct test is impossible because "a team cannot start before a lead model turn in the test harness". A team can be started that way with the existing helpers. This probe passes against the current code:

```python
service, *_ = build_team(runner=RecordingRunner(), agent_lead_model_id=LEAD, agent_model_id=HAIKU)
sid = service.create_session(ALICE, "compare", mode="supervised").session_id
lead = service.store.load(sid).session          # RecordingRunner never runs the loop
assert not lead.model_id                         # printed: None, turns: 0
service.team.spawn_workers(lead, [("A", "brief a", None), ("B", "brief b", None)])
assert service.store.load(sid).session.team.model_id == LEAD   # printed: us.anthropic.claude-opus-9
```

No existing test reads the lead's `TeamInfo.model_id`: `git grep "team.model_id" -- tests/agent` returns one line, `tests/agent/test_team_cancel.py:264`, which reads a worker. `test_critic_counts_the_configured_lead_before_its_first_turn` (`tests/agent/test_team_role_models.py:62-64`) uses a lead with `team=None`, so it never reaches `_attach`. Reverting `backend/agent/team.py:972` would therefore fail no test. I did not revert it to prove this, because source edits were not allowed.

Suggested: add the eight lines above to `tests/agent/test_team_role_models.py`.

### S3. Report claim about the config test run is not supported
The report says "`tests/test_config_and_pricing.py` collected 0 tests". That path does not exist (`Test-Path tests\test_config_and_pricing.py` is False). The file is `tests/backend/test_config_and_pricing.py`. So the fix round changed `backend/config.py` without running the config tests.

I ran them: the four `tests/backend` files that call `problems()` give 106 passed. The gap is closed, but the report line should be corrected.

## Nits

### N1. The "worker never gets the lead model" test is built by hand
`tests/agent/test_team_role_models.py:94-112`.
- The pool is a hand-made `ConverseClientPool` with `SimpleNamespace` clients, and the worker is a `SimpleNamespace` whose `model_id` is set to `HAIKU` by the test. It does not go through `pick_models`, `_child` or the wiring factory (`backend/agent/wiring.py:166-172`).
- Line 103 asserts `pool.get("") is lead_client`. That is the one case where a member does get the lead client (`backend/agent/team.py:392-393`), which is the opposite of the test's name. A member id is empty only when both `ML_FACTORY_AGENT_MODEL_ID` and `ML_FACTORY_BEDROCK_MODEL_ID` are empty, which `problems()` reports when the agent is enabled.
- The real wiring is correct. Probe output with `agent_lead_model_id=LEAD`, `agent_model_id=HAIKU`, no injected client: lead client `BedrockConverseClient us.anthropic.claude-opus-9`; `pool.get(HAIKU)`, `pool.get(CLAUDE)`, `pool.get(NOVA)` each return a separate client with that id; `pool.get(LEAD)` is the lead client.
- With an injected client the pool has no factory and every member gets the lead client (`backend/agent/team.py:394-395`; probe: `pool.get(HAIKU) is lead: True`). Production does not inject one: `mcp_server/app.py:72` calls `build_container(settings)`.

### N2. The card test asserts `same_model` only as True
`tests/agent/test_team_role_models.py:164, 168, 171`. Reviewer and critic overrides both share a family with an author, so all four flag asserts expect True. A flag stuck at True would pass this test. The False case with an override is covered only at unit level (lines 54-59), and the False case on a card only on the default path (`tests/agent/test_team_critic.py:192`, `tests/agent/test_team_spawn.py:88`).

### N3. `prompts.py` docstring is now false, and the None path is tested with an empty registry only
`backend/agent/prompts.py:135` still says "``session`` is accepted for the stable signature and is unused". The session decides the role text. The sentence is unchanged from HEAD, where it was true.

`tests/agent/test_results_pipeline.py:312` calls `system_prompt(None, ToolRegistry())`, an empty registry. With the full registry and no session the prompt contains the lead text (probe: `session=None, full registry -> lead text: True`; with `allow` denying all: False). That behaviour is reasonable and untested. Production always passes a session (`backend/agent/loop.py:1431`).

### N4. The settings comment was not updated with the docs
`backend/config.py:204-205` still says "Lead: replaces the agent model for the lead session". Fix 4 corrected the README and the env example to "every agent session"; the comment beside the setting kept the old wording.

### N5. The stage test now allows ten tools without a stage, and a member's stage bar is misleading
`tests/agent/test_activity.py:205-225`. The equality assert is strict, so a new unstaged tool still fails the test. Good.

A session that used only team tools gets the first stage marked current (`backend/agent/activity.py:239-246`). Probe with one succeeded `get_review_evidence` call: `[('Data', 'current'), ('EDA', 'todo'), ...]`. The team lanes use only `phase` (`backend/agent/view.py:300`). I did not check whether the page ever shows the stage bar of a member session.

The report lists nine team tools; the file has ten. `start_plan_critic` (line 217) was added by the later plan-critic work (file written 09:47, report 09:14). Not an error in the report.

### N6. One long line
`tests/agent/test_team_role_models.py:78`. `ruff format --check` would reformat it; `ruff check` passes. I found no rule in `pyproject.toml` or `AGENTS.md` that makes `ruff format` a gate.

## Report claims checked

| Claim | Result |
|---|---|
| "The message now appears once" | Supported. Probe with all four ids bad: 4 messages with teams off and 4 with teams on; none contains the value. `_team_problems` has no other caller that needs the role messages (`backend/config.py:411`). |
| "`pytest tests/agent`: 584 passed" | Not reproducible as a number: later work added tests. Now 624 passed, 0 failed. |
| "`ruff check .`: all checks passed" | Supported. |
| "`tests/fixtures/pre_agent_surface.json` untouched" | Supported. Last written 2026-12-25 17:08. It differs from HEAD by one line from earlier work. |
| "6 new tests (12 in the file now)" | Supported: 10 test functions, one with 3 parameters. |
| "Line endings kept (CRLF, except `test_activity.py`, which was already LF)" | Current state matches: `git ls-files --eol` shows `w/crlf` for `config.py`, `prompts.py`, `README.md`, the env example and `w/lf` for `test_activity.py`; `team.py` and `test_team_role_models.py` have only CRLF. "Already LF" before the fix cannot be checked. |
| "Finding 2 has no direct test: a team cannot start before a lead model turn in the test harness" | First half true, second half false (S2). |
| "`tests/test_config_and_pricing.py` collected 0 tests" | Wrong path (S3). |

## Security

Nothing new. Validation messages still never echo a setting value (checked with teams on and off). The prompt change adds only static role text. Model ids on approval cards are settings, not secrets.

## Outside the five fixes (already in the role-model feature)

- Region check covers only the agent model. `backend/config.py:413-423` calls `bedrock_region_mismatch` for `effective_agent_model_id` only. Probe in `us-east-1` with an `eu.` profile id: as the agent model 1 problem; as the lead model 0; as worker, reviewer and critic models 0. Since the lead id now serves every session, a wrong-region lead id passes startup and fails on the first model call. Worth a should-fix in a later round.
- The lead's `TeamInfo.model_id` is set once in `_attach` and never refreshed (the only later assignment is `s.model_id` at `backend/agent/loop.py:1470`). `critic_model` and `plan_critic_model` read it before `lead.model_id` (`backend/agent/team.py:1131-1136`, `717-722`), and the lead lane shows it (`backend/agent/view.py:298`). If the lead setting changes while a team session is open, `same_model` and the lane use the old id. From reading the code, not tested.

## Not verified

- No real Bedrock call, IAM check or browser check.
- Full suite outside `tests/agent` and the four `tests/backend` files not run.
- No fix was reverted to watch its test fail (no source edits allowed). The revert column in the verdict table is from reading the tests.
- Which edit broke the README fences.

## Comparison with baseline

Baseline: `docs/role_models_fix_review.md` (written 2026-12-28 09:15), read only after everything above was written. Both reviews find no must-fix item and agree that all five code changes are correct.

Line numbers differ between the two reviews (for example baseline `team.py:752-756`, here `team.py:968-974`) because the files were edited after the baseline was written. That is not a disagreement.

### Findings in both
| Topic | Baseline | Here |
|---|---|---|
| Fix 2 (lead `TeamInfo` fallback) has no test | Finding 1, Low | S2, should-fix |
| `prompts.py` docstring says `session` is unused | Finding 2, Low | N3, nit |
| `test_activity.py` is LF | Finding 4, Info | Row in "Report claims checked" |
| `test_activity` equality is strict, so new unstaged tools still fail | Checks table | N5 |

### Findings only here
- S1: all code fences in `infra/server/README.md` are broken (two backticks, 14 lines). The file was written again at 09:37, after the baseline, so the baseline may have read a correct file.
- S3: the report's config test path `tests/test_config_and_pricing.py` does not exist; the config tests were not run in the fix round. Run here: 106 passed.
- S2, second half: a direct test for fix 2 is possible with `RecordingRunner` and `spawn_workers`; shown by a passing probe.
- N1: the worker test uses a hand-made pool and a hand-set worker model, and asserts that an empty member id gets the lead client. The real wiring was checked by a probe and is correct.
- N2: the card test asserts `same_model` only as True.
- N3, second half: `system_prompt(None, ...)` is tested with an empty registry only.
- N4: the comment at `backend/config.py:204-205` still says "for the lead session".
- N5, second half: a member that used only team tools gets the "Data" stage marked current.
- N6: `ruff format --check` would reformat one test file.
- Outside the fixes: no region check for the role model ids; the lead's `TeamInfo.model_id` is never refreshed.
- Wider runs: all of `tests/agent` (624 passed) and four `tests/backend` config files (106 passed). The baseline ran two test files.

### Findings only in the baseline
- Finding 3: `test_bad_role_id_with_teams_enabled_is_reported_once` checks the lead id only, not the worker, reviewer or critic ids. I agree. My probe covers the gap as a one-off check (four bad ids with teams on give four messages), but no test in the repo does.
- The baseline states that it did not read the whole env example. I read the lead lines (`infra/server/ml-factory.env.example:72-74`); they match the README.

### Disagreements
- Quality of the new worker test. Baseline: "The pool/loop test checks real client objects and the loop's `_client_for`... None are tautologies." Here: the client objects are `SimpleNamespace` stand-ins, the worker's model id is set by the test itself, and the production factory is not exercised (N1). The `_client_for` assert is real; the pool part mostly restates how the test built the pool.
- Why fix 2 is untested. The baseline accepts the report's statement that no test can reach the line. The probe in S2 reaches it.
- Severity of the missing fix 2 test. Baseline: Low. Here: should-fix, because the test is eight lines and a revert of `team.py:972` currently fails nothing.
