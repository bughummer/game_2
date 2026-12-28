# Critic review fixes

Nothing is committed or pushed. CRLF kept. No change to the MCP tool list or `tests/fixtures/pre_agent_surface.json`.

## Findings

| Id | Fixed | Change | Test (all in `tests/agent/test_team_critic.py` unless noted) |
|---|---|---|---|
| S1 | yes | `_declined(..., failed=False)` counts only REJECTED/REFUSED; a FAILED start gets "The critic could not start (<error_code>), so the pick was not argued against." The gate still never re-asks after a failure. | `test_a_failed_critic_start_is_not_called_declined` |
| S2 | yes | `_free_form_baseline` returns `None` for an empty `naive_baseline`. | `test_extractor_reads_the_real_free_form_result_and_ignores_an_empty_baseline` |
| S3 | yes | `get_holdout_evaluation` -> `_holdout` (`holdout_evaluation_completed`, true only when summary `status == "completed"`); `get_validation` -> `_validation` (`validation_completed`, `validation_labels_present` from `report.labels_present`, `status`). Shapes read from `backend/api/views.py:holdout_summary` and `backend/services/validation.py`. | `test_holdout_and_validation_have_their_own_facts_and_need_a_completed_status` |
| S4 | yes | Inputs built from `ComparisonReport`, `LeakageReport`, `PreflightCheck`, `FreeFormResult`, `ValidationReport` with `.model_dump(mode="json")`. Holdout input comes from the real `holdout_summary()` with a stub status object (report=None), because `HoldoutEvaluationReport` is not needed for the fields read. `start_training` facts are still only covered by the old hand-built test (its result is a dict built in `tools_training.py`, no contract model). | `test_extractors_read_the_real_comparison_report`, `test_extractor_reads_the_real_leakage_report`, `test_extractor_reads_the_real_preflight_check`, plus the two above |
| S5 | yes | `number_check` now has `lead_answer_unverified_count` (a count) instead of `in_lead_answer`. Worker-claim numbers and the critic's own mark check (`critique_marks`) are unchanged. | `test_the_critic_packet_gets_a_count_not_the_leads_own_numbers` |
| N1 | yes | `spawn_critic` re-checks `critic_state == "none"` inside the lead transaction and raises `ConflictError`. | `test_a_second_critic_start_inside_the_lock_is_refused_and_leaves_no_child` |
| N2 | yes | `assistant.js`: `delete S.keys.critic` when the team is absent and when the panel is hidden. The state object (`keys: {}`) was already new per opened session. | `test_the_critic_panel_cache_is_cleared_when_the_panel_hides`; JS parsed with esprima |
| N3 | yes | `collect` keeps only the latest `get_comparison` per experiment (by `finished_at`, then order); stale calls leave the facts and the packet calls. | `test_only_the_latest_comparison_per_experiment_counts` |
| N4 | yes | The failure path removes the discarded child from `lead.team.children`. | same test as N1 (asserts children unchanged) |
| N5 | yes | Default-on flow in the old suite: review card, then a `start_critic` card, session waiting for approval. | `tests/agent/test_team_spawn.py::test_default_on_critic_is_asked_after_the_review_with_a_card` |

Failing-first: I temporarily reverted S1, S2, S3, S5, N1, N4 and N3 in the source and ran `test_team_critic.py`. Six new tests failed (S2, S3, N3, S1, S5, N1/N4). The source was then restored from a backup. The S4 tests have no old behavior to fail; they guard against engine renames. The N2 test fails when the two `delete` lines are absent (count 0).

## Tests run (targeted only)

- `tests/agent/test_team_critic.py tests/agent/test_team_spawn.py tests/agent/test_team_review.py tests/agent/test_team_review_fixes.py tests/agent/test_web_ui_assets.py tests/agent/test_team_misc.py tests/agent/test_team_budget.py tests/agent/test_team_approvals.py tests/agent/test_team_routes.py`: all passed (1 skipped before esprima was installed).
- After installing esprima: `test_team_critic.py` plus the inherited manifest test: 34 passed, none skipped.
- `ruff check .`: clean. `ruff format` on the four Python files touched.
- `scripts/inherited_manifest.py --write` run; `tests/inherited_manifest.json` shows no change in `git status`.

## pre_agent_surface.json

`tests/fixtures/pre_agent_surface.json` differs from HEAD by one added line: `"POST /experiments/{experiment_id}/stop"`. Not edited. It comes from the uncommitted experiments stop route, not the critic.

## Unverified / notes

- `esprima` was not in the venv. I ran `pip install esprima` in `.venv` (dev tool only, not added to any dependency file).
- The real `get_leakage_findings` tool output (`tools_experiments.py`) has no `checks_executed` or `checks_skipped`, so those two counts read 0 in a live run. The test uses the contract dump, which has them. Not changed (out of scope); worth a follow-up.
- Real multi-agent run, browser behavior, and `scrub_sensitive` on plain URLs: not checked.
- A real FAILED `start_critic` through the loop was not run; S1 is tested on a session built with a FAILED record.
- Files touched: `backend/agent/critic.py`, `backend/agent/team.py`, `backend/api/ui/assistant.js`, `tests/agent/test_team_critic.py`, `tests/agent/test_team_spawn.py`.
