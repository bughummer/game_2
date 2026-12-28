# Review: trigger slices 1-2

Date 2026-12-28. Review only. No source or test file changed, nothing committed, no AWS call.
Read: `docs/trigger_slices_report.md`, the diffs of `ml_engine/contracts/pipeline.py`,
`ml_engine/io/layout.py`, `backend/config.py`, `backend/orchestration/sagemaker.py`,
`scripts/inherited_manifest.py`, `tests/inherited_manifest.json`, the env example, the two new test
files, the golden file, `docs/pipeline_trigger_design.md` against `docs/pipeline_trigger_design_review.md`.

## Verdict

No must-fix item. Manual scoring is unchanged (by reasoning, see A). The loop guard holds for every
bypass I tried at the prefix level. Two should-fix items: the layout helpers do not validate
`trigger_id` themselves, and the design file names a module that does not exist.

Run results (one process each): `test_trigger_slice1.py` 39 passed, `test_scoring_job_spec.py` 6
passed, `test_inherited_manifest.py` 4 passed, `test_iam_policies.py` 21 passed, `ruff check .` clean.

## Findings, by severity

### Should fix

**F1. Layout helpers trust `trigger_id`** (`ml_engine/io/layout.py:618`, `:627`, `:683`, `:645`)
- `trigger_incoming_filter`, `trigger_matches_incoming` and `TriggerLayout.for_trigger` take any string.
  Probed: `".."` gives prefix `triggers/../incoming/`; `""` gives `triggers//incoming/`; `"t1/incoming/x"`
  gives a filter nested inside trigger `t1`'s incoming folder; `"a/b"` gives a two-level folder.
- `trigger_prefix_problems` refuses all of these, but only by accident (the id becomes one path element
  that no split segment equals, or `..` fails `_clean_segments`). It never says "bad trigger id".
- The safe path is `TriggerRecord`, whose pattern (`pipeline.py:48`) refuses these ids (tested at
  `test_trigger_slice1.py:71`). Slice 3 will build the rule filter from a string, not always from a record.
- Fix: one check of `trigger_id` against `TRIGGER_ID_PATTERN` in `TriggerLayout.for_trigger` and
  `trigger_incoming_filter` (raise), and a first problem line in `trigger_prefix_problems`. Add one test
  for `".."`, `""`, `"a/b"` on the helpers, not only on the record.

**F2. Design table names a module that does not exist** (`docs/pipeline_trigger_design.md:20`)
- It says the shared scoring function is in `backend/orchestration/scoring_spec.py`. The file does not
  exist; the code is `scoring_plan` and `build_scoring_request` in `backend/orchestration/sagemaker.py:214`
  and `:250`. The report (`trigger_slices_report.md`) has it right. Fix the design table.

### Consider

**F3. The contract does not enforce the prefix rules** (`ml_engine/contracts/pipeline.py:80-83`)
- `TriggerRecord` accepts any `input_prefix` / `output_prefix` strings. The loop guard lives in
  `trigger_prefix_problems`, a separate function the service must remember to call. A record loaded from
  S3 (edited by hand, or written by older or newer code) is not re-checked. A pydantic `model_validator`
  that calls it (ml_engine can import layout; it already does elsewhere) would make the guard part of the
  type. Slice 3 must at least call it on create and on load.

**F4. `output_prefix` is allowed to collide with the trigger's own folders** (`layout.py:669`)
- Allowed: `triggers/t1/runs`, `triggers/t1/runs/<hash>`, `triggers/t1/trigger.json`. None can start a
  loop (not under `incoming/`), but `runs/` is where the job writes (`TriggerLayout.run_base`), and
  `trigger.json` is the record key. The reserved set holds `seen`, `failed`, `rejected` only. Add
  `runs` and the record file name to it.
- Also: the design says the job writes under `runs/<hash>/` (`--artifact-base`), so `output_prefix` is not
  used by any built code. It is a stored field with no consumer yet. Say what it means in slice 3 or drop it.

**F5. Odd characters pass the prefix check** (`layout.py:633`)
- Probed and accepted: trailing space, newline, NUL, `%69ncoming`, a fullwidth slash, a lookalike letter,
  and different case (`Incoming`). None can match the rule filter (S3 and EventBridge prefix matching is
  case-sensitive and literal), so there is no loop. They would still create unreadable keys. A conservative
  character class (`[A-Za-z0-9._=-]` per segment) would remove the class. Low.

**F6. ARN checks are `startswith("arn:aws:iam::")`** (`backend/config.py:342`)
- Refuses other partitions (`aws-us-gov`, `aws-cn`). Fine if the account is commercial. The message names
  the setting and the required start, never the value (verified: no value is formatted into any message).
  The same check does not look at account id or role name. Low.

**F7. Python `re` accepts a trailing newline for the id pattern** (`pipeline.py:48`)
- `re.match(TRIGGER_ID_PATTERN, "abc\n")` is true because of `$`. Pydantic refuses it (probed), so the
  record is safe. Anyone who reuses the constant with `re` directly (a future route, the CLI) gets the hole.
  Use `\Z`, or `fullmatch`, or note it. Low.

**F8. Mixed work in the same files**
- `layout.py:557` (`AgentLayout.team_ledger`) and most of the `config.py` diff (team, stream, role models)
  belong to the earlier live-team work, not to slices 1-2. The manifest description for `layout.py` does not
  mention `team_ledger`. Not a defect of these slices; it means "the diff of these files" cannot be reviewed
  alone, and a commit must split by hunk. Related: the env example says `AGENT_STREAM_MAX_CLIENTS` is
  "1-64" while `config.py:456` allows 1-16 (from the stream work).

**F9. Design text details** (`docs/pipeline_trigger_design.md`)
- Line 163 says the job name is `mlf-trigger-<hash>`. The code builds it with `job_name(experiment_id,
  token, "scoring")`, so with the pseudo experiment id `trigger-<id>` it is `mlf-trigger-<id>-<token>-scoring`
  (hashed down to 63 characters when long). The IAM scope `processing-job/mlf-trigger-*` still matches.
  Make the text match.
- Line 241 says ten settings; the list at section 8 has nine. Trivial.
- Rule filter: `trigger_incoming_filter` is relative to the artifact root. The real S3 key has the root
  key prefix in front. Slice 3 must prepend it. Nothing tests that join yet (nothing can).

## Checks, with the answer

### A. Manual scoring is unchanged
- Old path: `arguments = base_args + ["--scoring-id", id]`, `_processing_plan(...)` with
  `instance = compute.processing_instance_type or settings.processing_instance_type`, `volume_size_gb` and
  `max_runtime_seconds` from settings, name `job_name(exp, token, "scoring")`, stage `"scoring"`,
  `JobKind.PROCESSING`. New path: `scoring_plan` builds the same fields in the same order
  (`sagemaker.py:214-247`); the planner passes `layout.base` as artifact base and
  `compute.processing_instance_type` as instance (`:451-470`). Then `_start_side_job` applies the same
  `dataclasses.replace(plan, image_uri=image_uri)`. Argument list, name, compute and image are equal by
  reading the old and new code side by side.
- Side effects are the same: same `new_execution_id`, `_open`, `_submit`, failure handling.
- Other side jobs: they pass `planner=None`, so the `else` branch (`:564-570`) is the old code line for
  line. `compute_override` and `extra_arguments` are ignored when a planner is given; scoring uses neither.
  Not a bug today. A future caller that passes both would lose them silently; a comment would help.
- Golden file: **not provable from git.** `tests/fixtures/scoring_job_spec_golden.json`,
  `tests/backend/test_scoring_job_spec.py` and `test_trigger_slice1.py` are untracked, and `sagemaker.py` has
  uncommitted changes, so there is no history to compare. The claim "captured before the refactor" rests
  on the report. I did not re-capture it from `HEAD` (that needs a separate checkout and `build_scoring_request`
  does not exist there). The content is consistent with the old code by reasoning: arguments, entrypoint
  `jobs.scoring.main`, 3600 s, `ml.m5.large`, 30 GB, three tags. Also `test_scoring_job_spec.py` compares
  the real `start_scoring` output (through the fake SageMaker client) with the golden file, so a later drift
  fails. Weakness: the test only covers default and pinned image, one experiment; a `compute.json` with a
  custom `processing_instance_type` is not in the golden set.

### B. Loop and prefix guard
Probed with `trigger_prefix_problems("t1", "triggers/t1/incoming/", out)`:

| Output prefix | Result |
|---|---|
| `triggers/t1/incoming`, `.../incoming/`, `.../incoming/x` | refused |
| `triggers/t1` (contains incoming), `triggers` | refused |
| `.../out/../incoming`, `..//incoming` (double slash) | refused |
| `Incoming`, lookalike letter, trailing space, fullwidth slash, `%69ncoming`, newline, NUL | accepted, cannot match the rule (see F5) |
| `triggers/t1/seen`, `failed`, `rejected` | refused (not probed one by one; code at `:669`) |
| `triggers/t1/runs`, `runs/h`, `trigger.json` | accepted (F4) |
- Trailing slash on input and output is normalised (`_clean_segments`). Backslash, `://`, leading `/`,
  empty, `.`, `..` segments are refused.
- `t1` and `t10`: the filter prefix ends with `/`, so `triggers/t1/incoming/` never matches `triggers/t10/...`.
- Another trigger's output cannot reach this trigger's incoming: all paths are under `triggers/<own id>/`
  (F1 is the only way this fails, via an unchecked id).
- Output equal to or containing incoming: refused. Property tests at `test_trigger_slice1.py:168` and `:179`.
- Not covered by any test: a bad id passed to the helpers (F1), the root key prefix join (F9).

### C. Model view and URIs
- `TriggerRecord.model_view()` excludes `rule_arn` and `machine_arn` (`pipeline.py:99`, tested at
  `test_trigger_slice1.py:63`). Prefixes are relative, so no bucket or `s3://` URI is in the view.
- `model_view()` is opt-in: `model_dump()` still carries the ARNs. Nothing uses it yet (no tool built), so
  the safeguard depends on slice 4 using it. The slice 4 tool test should assert that no `arn:` or
  `s3://` string appears in a tool result.
- `passthrough_columns` and `name` are user text and appear in the view. Same class as other tool output.

### D. Settings
- `triggers_enabled` is false; three ARNs are empty; defaults match the `TriggerCaps` ranges
  (`config.py:228-238`, `pipeline.py:61-66`). `test_triggers_are_off_by_default...` covers it.
- Messages name the variable and the required start only; no value is echoed (`config.py:331-345`).
- No env read outside `backend/config.py`: grep of `ml_engine/` for `os.environ`, `getenv`, `import backend`
  found nothing. The new code in `sagemaker.py` reads settings objects only.

### E. Additive contract changes and older readers
- `pipeline.py` gains new classes only; `PipelineVersion` is unchanged. `layout.py` gains constants,
  functions and a class; no inherited path changes (the manifest test passes with re-recorded entries and
  unchanged inherited hashes). Older code never lists or reads `triggers/`, so it cannot meet a
  `TriggerRecord`. `TRIGGER_SCHEMA_VERSION = "1.0"` is set, but `StrictModel` forbids unknown fields, so
  a future 1.1 record with a new field will fail to load in 1.0 code. Same as the rest of the project.

### F. AGENTS.md platform rules
- Paths only in `layout.py`: the new trigger paths are all there. `sagemaker.py` builds no trigger path.
  The design string `triggers/<id>/runs/<hash>` is passed in by the caller through `artifact_base`. Good.
- `ml_engine` imports nothing from `backend`: confirmed.
- Manifest: both entries re-recorded; `scripts/inherited_manifest.py` text updated. It does not mention
  `team_ledger` (F8).
- Model never sees storage URIs: see C.
- IAM tests untouched and passing. The design correctly lists the two test changes as owner decision 9.

### G. Design against review S1-S7
S1 (PassRole test, ListTags, name scope, KMS): in section 5 and decision 9. S2 (no `output_uri`,
`--artifact-base`): section 6, decision 11, and the code agrees (`scoring_plan` takes `artifact_base`).
S3 (execution name unverified, key = bucket|key|etag|versionId): section 3. S4 (multipart etag,
versioning): section 3 items 1, 4. S5 (copy with `CopySourceIfMatch`, create-time resolution): section 4
items 3, 4, decision 10. S6 (raw column list, job not cheap, redundant marker): section 4 item 5. S7
(retry, job-name derivation, stop on `.sync` unverified, `TimeoutSeconds`): sections 4 item 9 and 6. The
12 decisions and the 8 gaps are present. One mismatch: F9 job name; and F2 module name.

## Not verified
- Golden file capture time (no git history; reasoning only).
- Behaviour against real AWS: whether a rule accepts the filter, EventBridge case and unicode handling of
  prefixes (stated from the documented literal matching, not tested).
- Full suite not run (memory). I did not run the other tests the report lists
  (`test_sagemaker_orchestrator.py`, `test_pipelines.py`, `test_config_and_pricing.py`); I relied on the
  report for those and on reading the diff for other side jobs.
- The agent, team and stream hunks in `config.py` and `layout.py`.
- IAM files for triggers do not exist yet, so nothing was checked there.
