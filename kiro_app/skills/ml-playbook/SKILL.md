---
description: End-to-end classical ML flow on ML Factory (data, target, EDA, leakage review, features, preflight, training, compare, validate, score, report) with the real MCP tool names, cost rules and known limits.
always: false
---

# ML playbook for ML Factory

Use the tools of the `ml-factory` MCP server only. Do not invent tool names. Numbers come from tool results, never from you.

## Cost rule (read first)

These steps start SageMaker jobs or Bedrock calls and cost money. Name the step, say what it will do, and wait for the user's yes before each one:

- `create_experiment` (starts EDA)
- `approve_features`, `define_derived_features` (start a profiling job)
- `start_training`, `rerun_training`
- `start_holdout_evaluation`, `start_batch_scoring`, `start_ablation`
- `propose_features_tool`, `investigate_leakage`, `interpret_results` (Bedrock)

After a start call, poll the status tools. Do not poll in a tight loop; report the state and ask the user whether to wait. To cancel training, offer `stop_training` (needs the experiment id). `delete_experiment` also stops running jobs; use it only if the user asks.

## Flow

1. **Goal and data.** Ask what the user wants to predict and why. Call `list_datasets` and let the user pick one. Do not ask for paths or S3 URIs. If the data is not listed, tell the user to upload it in the ML Factory web UI (`request_dataset_upload` only returns a link you cannot use). `register_dataset` takes a URI from a `list_datasets` result; do not show that URI.
2. **Target and problem type.** Confirm the target column and the problem type (`auto`, or as the user states). Ask one question at a time.
3. **Experiment and EDA.** After confirmation, `create_experiment` (name, dataset_uri from the list, target_column, problem_type). Then check `get_experiment` until EDA is done. Use `preview_dataset` for a bounded look at columns. `get_report` with kind `eda` and `generate_report` with kind `eda` give the EDA report.
4. **Business context.** Ask in plain language what the model is for and when it will be used. Save it with `set_business_context` (objective, prediction_scenario; optional entity_id_column, temporal_columns). Read it back with `get_business_context`.
5. **Leakage review.** `get_leakage_findings` for the rule findings. `investigate_leakage` (Bedrock, confirm first) then `get_leakage_investigation`. Findings are advice. For each warning, ask the user and record the answer with `decide_leakage_warning`; then `apply_leakage_exclusions`.
6. **Features.** `get_feature_review` for the table and recommendations. Optional: `propose_features_tool` or `define_derived_features` (restate the exact spec, ask whether each input is known at prediction time), then `get_feature_proposals`, `approve_features`. Save the keep-list with `decide_features` (full list of kept names, optional exclusion_reasons).
7. **Preflight.** `preflight_check`. Show blockers and warnings. Do not start training with a blocker. Name unresolved leakage warnings.
8. **Training.** Confirm models, metric and split (`split_strategy`: random, stratified_random, group, temporal; `evaluation_mode` single_split or cv). Set only parameters the user asked for. Then `start_training`. Check `get_training_status` and `get_execution_status`. Failed jobs carry a diagnosis; "Unknown" means do not guess.
9. **Compare.** `get_comparison` for ranking and metrics. Also `get_threshold_analysis` (binary), `get_permutation_importance`, `list_runs`, `compare_experiments` (say when scores are not comparable). `start_ablation` then `get_ablation` and `investigate_leakage_post_training` if a feature looks too strong.
10. **Validate and score.** `start_holdout_evaluation` on a dataset from `list_datasets`, then `get_holdout_evaluation` (if rows overlap, report the unseen-rows numbers). For new data: `start_batch_scoring`, then `get_batch_scoring`. `get_download_link` returns a signed URL; use it only on request, and prefer pointing the user to the web UI.
11. **Report.** `generate_report` (model_comparison) and `get_report`. Optionally `interpret_results` (Bedrock). `get_environment` for reproducibility. Answer briefly and name the tools your numbers came from.

## When to ask the user

- Missing or unclear goal, target, metric, split or timing of the data.
- Before every paid step (see the cost rule).
- Every leakage decision and every feature keep/exclude choice.
- Whenever a tool result is surprising or a job failed.

## Known limits of this MCP surface

- `get_feature_review` has no paging. `decide_features` needs the full keep-list. On very wide tables (about 500 columns or more) the model reply may be cut off. Say so, then stop and ask the user. Do not guess a 500-name list. Suggest doing the feature step in the ML Factory web UI.
- The MCP list has no exclude_features, no pipelines, no scoring by pipeline and no S3 picker. Say so instead of improvising.
- Datasets must already be uploaded; you cannot upload.
- Tool results (statistics, column names) are sent to the Kiro Crew model. Do not ask for raw rows or secrets.
