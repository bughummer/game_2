# SageMaker unattended-resource audit (read-only)

Date: 2026-12-28. Account 857753985214, profile canvas, region us-east-1 (the env example sets `ML_FACTORY_AWS_REGION=us-east-1`, `infra/server/ml-factory.env.example:6`; no other region is configured). Nothing was changed, started or stopped.

## Short answer

- ML Factory starts only two SageMaker resource types: **training jobs** and **processing jobs**. It does **not** create notebook instances, Studio apps/spaces/domains, endpoints, batch transform jobs, tuning jobs or compilation jobs. A grep of `backend/`, `ml_engine/`, `mcp_server/` finds only `create_training_job` and `create_processing_job` (`backend/orchestration/sagemaker.py:789`, `:800`). Batch scoring is a processing job, "no endpoint" (`sagemaker.py:393`, `mcp_server/server.py:988`).
- Every job it starts has a hard time limit, so none can run forever. But nothing sweeps jobs if the server dies, and the dollar budget guard is off by default.
- Live account: **no job, endpoint or notebook instance is running.** One Studio JupyterLab app is InService, and it is not from ML Factory.

## Findings ranked by risk

1. **Studio JupyterLab app InService, not ML Factory** (live). Domain d-gwt8hkaaeewj (QuickSetupDomain-20261029T135565), space `First`, app `default`, ml.m5.2xlarge, created about 1 h ago, last user activity 10:27 today (in use now). No idle-shutdown (AppLifecycleManagement) is set on the space or the domain. If left open it bills until someone stops it. 5 domains and 16 spaces exist; only this one has a running app.
2. **No sweeper / reaper for ML Factory jobs.** If the server dies, the job keeps running until its own limit (1 h training/processing, 2 h free-form, spot wait up to 1 h). The poller resumes tracking on restart (`backend/tracking/poller.py`, header lines 1-14); it never stops jobs by age. Worst case is bounded by those limits.
3. **Session failure or abandonment does not stop jobs.** Only `cancel` stops them (`backend/agent/service.py:1303`, default `stop_jobs=True`; `_stop_jobs` at `:1348`, called `:1415`). A failed, expired or abandoned session leaves running jobs to finish by themselves. The web UI also has Stop jobs and Delete (route `POST /experiments/{id}/stop`). `stop_jobs=False` and `mlf cancel --keep-jobs` let jobs finish on purpose.
4. **Budget guard is off.** `enforce_budget: bool = False` (`backend/config.py:122`). With it off, nothing prices jobs and the session 10 USD cap does not see SageMaker cost. When on, it refuses jobs it cannot price (`backend/orchestration/guards.py:93-140`). It reads a local price file, which conflicts with the project rule to use live AWS prices. Not changed here.
5. **Free-form runs run model-written code, up to 2 h, optional spot.** They need approval in every mode, including Autopilot (`backend/agent/tools_free_form.py`, `backend/services/free_form.py:264-282`). Instance types are limited to `allowed_instance_types` plus `allowed_free_form_instance_types` (`guards.py:42-76`, `config.py:80-92`).
6. `training_retry_attempts` is unset (`config.py:111`), so SageMaker does not retry a failed training job. Good for cost.

## Part 1: resource table

| Resource | Started by | Limit | Spot | Stopped by cancel / stop_jobs | Server dies / abandoned | Cost guard |
|---|---|---|---|---|---|---|
| Training job (models, CV folds) | `SageMakerOrchestrator.advance`, `sagemaker.py:789`; request built `:206-263` | `MaxRuntimeInSeconds` = `training_max_runtime_seconds` 3600 (`config.py:86`); CV may override (`config.py:141`) | Yes by default (`spot_enabled=True`, `config.py:95`); on-demand refused unless fallback (`guards.py:78-90`). `MaxWaitTimeInSeconds` = `max_wait_seconds` (`sagemaker.py:229-231`); `spot_max_wait_seconds` 3600 (`config.py:96`) | Yes: `stop_training_job`, `sagemaker.py:563`, via `cancel`, Stop, Delete, `stop_training` | Runs to its limit. No sweeper. Poller resumes tracking on restart | Instance allow-list, max 5 parallel jobs per experiment (`config.py:97`), CV fold cap (`config.py:139`), budget guard only if `enforce_budget` |
| Processing job (EDA, features, validation, report, scoring) | same, `sagemaker.py:800`; request `:180-203` | `StoppingCondition.MaxRuntimeInSeconds` = 3600 (`config.py:87`, `sagemaker.py:199`) | No (not used for processing) | Yes: `stop_processing_job`, `sagemaker.py:565` | same | same |
| Free-form run (processing job running a script) | `FreeFormService`, `services/free_form.py:202-262`; approval required | `free_form_max_runtime_seconds` 7200 (`config.py:94`, `free_form.py:270`) | Optional `use_spot`; wait = max(runtime, 3600) (`free_form.py:271-277`) | Yes, same stop path | same | Approval card with code and hash; instance allow-list |
| Endpoint, batch transform, tuning, compilation | not started | n/a | n/a | n/a | n/a | n/a |
| Notebook instance, Studio domain/space/app | not started | n/a | n/a | n/a | n/a | n/a |

Tags on every job: `ml-factory:experiment`, `ml-factory:execution`, `ml-factory:stage`, `ml-factory:model` (`sagemaker.py:169-176`). A sweeper can use them.

Agent limits per session (AGENTS.md, owner decisions): 40 turns, 60 tool calls, 10 costly calls, 2 h active time, 10 USD estimated spend, 3 identical calls. A call the guards cannot price is never run unattended.
Background loops: status poller (30 s), agent watcher (15 s). They only read state.

## Part 2: live account (list/describe calls only)

Auth worked (assumed role, account 857753985214). Region us-east-1.

| Call | Result |
|---|---|
| list_training_jobs InProgress | 0 |
| list_processing_jobs InProgress | 0 |
| list_transform_jobs InProgress | 0 |
| list_hyper_parameter_tuning_jobs InProgress | 0 |
| list_compilation_jobs InProgress | 0 |
| list_endpoints | 0 |
| list_notebook_instances | 0 |
| list_apps | 1: d-gwt8hkaaeewj / space `First` / JupyterLab `default` / InService / ml.m5.2xlarge / about 1 h old / last activity 10:27 |
| list_spaces | 16, all InService (a space costs nothing without a running app) |
| list_domains | 5, all InService |

The JupyterLab app belongs to the Studio QuickSetup domain, space owner `default-20261029T135565`. It is not an ML Factory resource: ML Factory cannot create apps.

## Part 3: advice (not implemented)

Already exist: max runtime on every job; spot max wait; instance allow-list; per-experiment parallel cap; session limits; approvals; cancel/Stop/Delete stop jobs by default; S3 lifecycle on the upload inbox.

To add, by value:
1. **Idle shutdown on Studio JupyterLab** (the real risk found): set `AppLifecycleManagement.IdleSettings` (for example idle 60 min, max 120) in the domain default user settings or on the spaces, in the console or with `update_domain`. Outside ML Factory. For classic notebook instances, a lifecycle config with an idle auto-stop script (none exist).
2. **AWS Budgets** alerts at 50/80/100% of a monthly limit, plus a Cost Anomaly Detection monitor on SageMaker.
3. **Sweeper** (cron or a poller step): list InProgress jobs tagged `ml-factory:experiment` older than N hours (suggest 3 h) and call `stop_training_job` / `stop_processing_job`. Start in report-only mode.
4. **Stop jobs when a session fails or expires**, not only on cancel (`service.py:1303`, terminal states in `loop.py`).
5. **Enable the budget guard** (`ML_FACTORY_ENFORCE_BUDGET=true`) once prices come live from AWS (project rule), not from a static file.
6. IAM: deny `sagemaker:CreateNotebookInstance`, `CreateEndpoint`, `CreateApp` on the ML Factory role. I did not read `infra/iam/control_plane_policy.json`.
7. Keep `training_retry_attempts` unset.

## Not verified

- Other regions (only us-east-1 checked; ML Factory is configured only for it).
- IAM policy contents; whether `enforce_budget` is set on the real server (`.env.docker` not read); whether a sweeper exists outside this repo.
- Completed or stopping jobs and billing history (Cost Explorer not queried).
- Side-job and CV compute sections of `sagemaker.py` were checked by grep only. Line numbers come from grep and may be off by a few lines.
- Tags of the JupyterLab app and who started it beyond the space owner name.
