# Report plots and a findings page: design (revision 2)

Status: design only. Revision 2, 2026-12-28, answers `docs/report_plots_findings_design_review.md`
(the "review"). No source, test or other doc file was changed. No AWS call. No pytest run.

Goal (owner): "Plan plots and a findings page for reports." The reports should carry the idea of
`C:\Users\aaghazade\ai_factory\sample_reports` (plots, findings, EDA results, model training and
testing, scripts), not copy them. Owner, on this revision: "Revise the plan with Fable's fixes
first."

Every review claim used here was re-read in the code at the cited `file:line` before it was
adopted. Section 14 ("Review response") lists each review item with adopted / changed / rejected
and where it is handled.

Binding rules from `AGENTS.md`: every number shown comes from the engine, never from the model;
the model never sees raw rows, URIs or credentials; SageMaker-only compute; S3-only artifacts; new
paths only in `ml_engine/io/layout.py`; env reads only in `backend/config.py`; `ml_engine` imports
nothing from `backend`; unverified numbers are marked, not removed; inherited engine files change
only additively and are recorded in the manifest; time series and segmentation stay in free-form
scripts and their metrics are labelled `self_reported` (owner decision).

## 0. What changed in revision 2 (short)

1. Prose numbers use **keys, not digits** (section 5.3). The model writes `{key}` placeholders;
   code fills every number. The old reuse of `verify_narration` is dropped for this page.
2. Free-form tables have two strict kinds, are **re-checked by the control plane on read**, and
   only small numeric `metric_table`s reach the model (section 4).
3. Every value from a free-form run is shown `self_reported`, including SDK-computed metrics and
   backtest tables, with the note "engine formula, script inputs" (decision 10, section 4.4).
4. Report reads get an owner check in REST and MCP, in slice 1 (section 8).
5. SVG stays **out of the `Report` JSON**; figures are passed beside it to `render_html`
   (section 3.4).
6. Slice order is now 1, 3, 5, 6, 2, 4 (section 10). Slice 1 builds only bar, error-bar and dot.
7. The findings page gains the sample parts the first draft missed: forecast headline, numbers
   block, level check, asserted cutoff checks, hindsight risk, "not checked" line, metric
   definitions (section 5.1).

## 1. What exists today (checked at the cited lines)

- `ml_engine/contracts/report.py:19-45`: `ReportKind` (`eda`, `model_comparison`),
  `ReportSection` (`title`, `summary`, `rows: list[dict[str, str]]`, `notes`), `Report` with
  `source_artifacts`, optional `narrative` + `narrative_source` (`:44-45`). All contracts are
  `StrictModel` with `extra="forbid"` (`ml_engine/contracts/common.py:8-11`).
- `ml_engine/reporting/documents.py`: `build_eda_report`, `build_comparison_report`. Pure copies;
  values are formatted to strings by `_fmt` (`documents.py:19-24`, floats as `.4f`).
- `ml_engine/reporting/render.py`: plain inline-styled HTML, every value escaped. No images.
  Escape test: `tests/ml_engine/test_reporting_documents.py:232-237`.
- `backend/services/reporting.py:45-52`: `ReportingService(settings, repository, store)`, no
  session store. Writes `reports/<kind>.json|html` (`layout.report_document`, `layout.py:263`) and
  `.pdf` when WeasyPrint is installed. WeasyPrint is the optional extra `reports`
  (`pyproject.toml:35`, `weasyprint>=62`); it is not in `.venv` and not in the server image
  (`Dockerfile:36` installs `backend,mcp,cli,models,dictionary`).
- S3 writes carry no content type (`ml_engine/io/s3.py:133-136`), so the HTML report downloads as
  a file and stays out of the app's origin. Kept as is.
- Agent tools (`backend/agent/tools_reports.py`): `ReportKindArg = Literal["eda",
  "model_comparison"]` (`:23`), `generate_report` (`:64-69`, refs only), `get_report` (verbatim
  flag, `:120`), `interpret_results` (`ledger_source=False`, `:122-137`).
- Agent result shaping: `shape_result` (`backend/agent/results.py:402-437`) runs
  `scrub_sensitive` (`:211`), `_drop_rows` (`_ROW_KEYS` at `:61`) and `apply_governance`
  (`backend/governance.py:64`). Only tool results pass through it.
- REST (`backend/api/routes/reports.py`): POST `/experiments/{id}/reports` checks the owner
  (`:33-34`); `_get_report` does **not** (`:55-62`); download link checks the owner (`:69-70`).
  The POST builds the comparison report for any kind that is not `eda` (`:35-39`). `ReportKind(kind)`
  at `:59` raises `ValueError` on an unknown kind.
- MCP (`mcp_server/server.py`): `generate_report` checks the owner (`:804-805`), same `eda`/else
  dispatch (`:806-809`); `get_report` has **no** owner check and returns the whole report
  (`:825-827`).
- Nobody passes `narrative=`: not `routes/reports.py:36-39`, not `tools_reports.py:66-69`, not
  `mcp_server/server.py:806-809`. Only `tests/ml_engine/test_reporting_documents.py:214-221` does.
- Grounding today: `backend/agent/narration.py` (`NumberLedger.match` `:70-85`, digit regex
  `:35` mirrored from `ml_engine/reasoning/numbers.py:29`, `_RANKING` `:44-48`, ranking drop in
  `build_final_answer` `:237-240`). It matches numbers by value only. The review's probe (M1)
  shows why it cannot carry a findings page; section 5.3 replaces it for this page.
- Free-form job: the script runs in the job's own process (`jobs/free_form/main.py:206-240`,
  `exec` at `:224`). `report_metric` labels `self_reported` (`:68-72`); `report_engine_metric` is
  public and labels `engine` (`:74-78`); the SDK's `write_metrics` calls it
  (`ml_engine/sdk/results.py:18-26`). `naive_baseline` is a plain dict the script sets
  (`main.py:65`, `sdk/results.py:29-32`) and has no label. Metric names are unbounded strings
  (`ml_engine/contracts/free_form.py:165-168`).
- No module in `backend/services/` imports `backend.agent` today (grep, no match).

## 2. Gap table

| Sample part (file) | Tool today | Where / note |
|---|---|---|
| Result first, with the headline value (`forecast_jan2027_findings.md`: "73,686 calls, 80% range 64.7k to 83.9k") | partly | comparison summary has best model + score; no free-form headline with value, unit and interval |
| Method and setup: data, cutoff, model settings, script name | partly | "Experiment" section: target, problem type, metric, split, seed, feature counts. No hyper-parameters, no fingerprint, no image, no script |
| Backtest evidence: mean WAPE / RMSE / bias, weak months | no | `FreeFormResult.metrics` is a flat name -> value list; no per-period table |
| Variant x month tables (`prophet_ideas_summary.md`) | no | nothing holds a variant x period table |
| Tested and did not help | partly | comparison ranks every model; nothing states the gap against a noise band |
| Numbers block: weekly sums, weekday means | no | scripts can report only scalar metrics |
| Level check against recent actuals and past-year ratios | no | needs aggregates from the job |
| Asserted cutoff checks (`prophet_recursive_leak_checks.log`: one line per month) | no | free-form leakage screen exists (`layout.free_form_leakage`, `layout.py:404`) but is not reported; no record of cutoff asserts |
| Hindsight vs honest selection (`prophet_tuning_review.md`: nested 11.24 vs fixed 10.49) | no | no risk for "best variant picked on the periods it is scored on" |
| Metric definitions (pooled WAPE 10.90 vs mean of months 11.00; bias sign) | no | SDK has no WAPE or bias (`ml_engine/sdk/metrics.py:13-21`) |
| "Not checked" line (every sample review) | no | - |
| Risks | partly | warnings only; no derived risk list |
| Plot: actual vs forecast, interval, cutoff (`forecast_jan2027_chart.png`) | no | no image support; no series artifact |
| EDA results | yes | tables only |
| Model training and CV | yes | `build_comparison_report` |
| Confusion matrix | data yes, plot no | filled for classification, summed over folds in CV, `None` for regression (`ml_engine/evaluation/evaluator.py:180-185`) |
| Grid search results | yes, as entries | each grid point is its own model spec and ranks as its own entry in `comparison.json` (`backend/services/experiments.py:837`); no separate grid artifact |
| Test / validation results | partly | test evaluation yes; `ValidationReport`, `HoldoutEvaluationReport` have no report |
| Threshold analysis | no (in report) | `models/<m>/thresholds.json` exists, not reported |
| Scripts and run files | no | code + `content_hash` exist; no report links them |
| Written prose | partly | `Report.narrative` unused |
| Independent review page | partly | `TeamVerdict` / `TeamCritique` live in the agent session only |
| Recompute check table (`prophet_tuning_review.md` "Summary vs CSV") | no | nothing checks report numbers against artifacts |

## 3. Plots: where drawn, library, rules

### 3.1 Pick

Draw in the control plane, from small aggregated JSON artifacts, with a small pure-Python SVG
writer in `ml_engine/reporting/plots.py`. One format: SVG inline in the HTML; the PDF uses the
same SVG once proven (3.3).

Why: one source of numbers for plot, table and prose; redrawing costs no SageMaker job; jobs only
add small JSON aggregates; no new dependency (`matplotlib`/`plotly` sit in `.venv` but are not in
`pyproject.toml`); deterministic bytes, so tests compare exact output. Rejected: matplotlib PNG
in the job (ties style to job reruns, adds pixels as a second number source).

Raw rows never leave the SageMaker job. Drawing and down-sampling small aggregates in the
control plane is formatting, not compute.

### 3.2 Chart kinds per slice

| Kind | Slice | Used by |
|---|---|---|
| bar (horizontal, top N) | 1 | missing %, associations, importance, metric bars |
| error-bar | 1 | CV mean +/- std per model |
| dot (one row per entity) | 1 | per-fold scores, target quantile strip |
| line + band + date axis + cutoff marker + legend | 3 | forecast chart, daily error |
| period bars (signed) | 3 | WAPE / bias per month |
| heatmap | 3 (variant x period), 2 (confusion matrix), 4 (correlation) | |
| curve (x-y with markers) | 2 | threshold curve; ROC / PR / calibration in 4 |

Line rule (slice 3): the line **breaks on missing dates**. The sample chart has a gap between the
cutoff and the first forecast day; a line must not join across it. Points are drawn as separate
`polyline` runs, split wherever the next date is not the next period. Down-sampling keeps min and
max per bucket, so a single spike (the sample's 10,000) survives.

### 3.3 SVG writer rules (safety) and WeasyPrint

- Output is built only from an allowlist. Elements: `svg`, `g`, `rect`, `line`, `polyline`,
  `circle`, `text`, `title`. Attributes: `x`, `y`, `x1`, `y1`, `x2`, `y2`, `cx`, `cy`, `r`,
  `width`, `height`, `viewBox`, `points`, `fill`, `stroke`, `stroke-width`, `stroke-dasharray`,
  `opacity`, `font-size`, `text-anchor`, `transform` (only `rotate(<number>)` and
  `translate(<number>,<number>)`), `xmlns`, `role`, `aria-label`. Never: `script`, `style`,
  `foreignObject`, `a`, `use`, `image`, `href`, `xlink:href`, any `on*`.
- No input string ever goes into an element name, id, class, attribute name, colour or CSS value.
  Colours come from a fixed palette by index.
- Input strings appear only as text nodes and in `aria-label`, both via `html.escape(s,
  quote=True)`, after XML control characters (`\x00-\x08\x0b\x0c\x0e-\x1f`) are removed and the
  string is cut to `MAX_LABEL_CHARS = 60` (with "..." marking the cut).
- Numbers are written with one fixed format (`f"{v:.2f}"`, then trailing zeros cut) from finite
  floats only. NaN, inf and `None` are skipped and counted in the caption ("2 points not drawn").
- Presentation attributes only (no `style`), and every `svg` sets `width`, `height` and `viewBox`,
  which is the form most likely to work in WeasyPrint.
- Tests parse the SVG with `xml.etree.ElementTree` and assert every element and attribute is in
  the allowlist. Inputs: `<script>`, `"`, `'`, `&`, `]]>`, control characters, a 10,000-character
  label, NaN, inf, an empty series.
- WeasyPrint: not proven to render inline SVG text on our pin (review S3; issues
  [#1345](https://github.com/Kozea/WeasyPrint/issues/1345),
  [#2234](https://github.com/Kozea/WeasyPrint/issues/2234)). Slice 1 adds an opt-in test that
  renders one figure to PDF and is skipped when WeasyPrint is absent. The server image is not
  changed until that test has passed on a machine with WeasyPrint and pango (decision 9). Until
  then a PDF, when made, may lack figures; HTML is the reference.

### 3.4 Figures stay out of the Report JSON

`build_*_report` returns `(Report, list[ReportFigure])`, or the service calls a separate
`build_*_figures(...)` next to it; the figures are passed to `render_html(report, figures=...)`
only. The stored `reports/<kind>.json`, REST GET, MCP `get_report` and the agent `get_report` then
never contain SVG or series values, so nothing needs stripping and no per-surface strip can be
missed.

Contract (additive, engine side, not stored): `ReportFigure {section_title, title, kind, svg,
source_artifact, caption}` as a frozen dataclass in `plots.py` (not a `StrictModel` field of
`Report`). `Report` gains only `figure_titles: list[str] = []` per section, so the JSON says which
figures the HTML holds. Captions are code-written and hold no numbers except counts.

Rollback: because `Report` is a `StrictModel` (`common.py:11`), older code cannot read a report
JSON that has the new field (`figure_titles`, later `kind=findings`, `checks`). Reports are
derived artifacts and can be regenerated, so the risk is low: after a rollback, regenerate or
delete `reports/*.json`. Slice 1 adds a test that an old report JSON without the field still
loads.

### 3.5 Limits (constants in `plots.py`, not settings)

- <= 2,000 points per line after min/max bucketing.
- <= 40 bars per bar chart; the rest dropped with "N more not shown".
- Heatmap <= 30 x 30 cells.
- <= 200 KB per SVG; <= 30 figures per report; over the cap, a note replaces the figure.

## 4. Plots per report kind

Each plot names its slice. Only existing artifacts feed slices 1 and 2.

### 4.1 EDA report

| Plot | Data | Artifact | Slice |
|---|---|---|---|
| Missing % per column (bar, top 30) | `missing_percentage` | `eda/eda.json` `columns[]` | 1 |
| Target distribution (bar for classes; dot strip of quantiles for regression) | class counts / `NumericStats` | `eda/eda.json` `target` | 1 |
| Top target associations (bar, top 20) | `feature`, `score`, `method` | `eda/eda.json` | 1 |
| Numeric spread (dot strip q01..q99, top 20 by variance) | quantiles | `columns[].numeric` | 1 |
| Top categories per column (small bars) | `top_values` (raw cell values, `contracts/eda.py:51-58`) | `columns[].categorical` | 2 |
| Leakage findings by risk (bar) | findings by risk | `eda/leakage.json` | 2 |
| Histogram per numeric column (20 bins, bins < 5 rows merged) | edges + counts | none; profiling job | 4 |
| Correlation heatmap (top 30 numeric) | Pearson / Spearman | none; profiling job | 4 |
| Rows and target mean per period | period, count, mean | none; profiling job | 4 |

Category values are raw data. They may appear in the owner's HTML only. They never enter the
findings packet; if a future packet needs them, they pass through `apply_governance`
(`backend/governance.py:64`, `_SAMPLE_KEYS` includes `top_values` at `:61`).

### 4.2 Model comparison report

| Plot | Data | Artifact | Slice |
|---|---|---|---|
| Primary score per model, CV mean +/- std (error-bar) | `primary_score`, `cv.metrics[primary]` | `comparison/comparison.json` | 1 |
| Per-fold scores (dot, unstable flagged) | `cv.primary_fold_values`, `instability_flag` | same | 1 |
| Feature importance, best model (bar, top 25) | `best_model_importance.entries` | `report_data/experiment_summary.json` | 1 |
| Train vs validation per model (paired dots) | `metrics`, `train_metrics` | `models/<m>/metadata.json` | 2 |
| Permutation importance | `PermutationEntry` | `layout.model_permutation(m)` | 2 |
| Ablation | `AblationEntry` | `leakage/ablation.json` | 2 |
| Threshold curve (P, R, F1; 0.5 and best-F1 marked) | `curve[]` | `models/<m>/thresholds.json` | 2 |
| Confusion matrix heatmap | `MetricSet.confusion_matrix` (classification only, summed over CV folds) | `models/<m>/metadata.json` | 2 |
| ROC, PR, calibration, regression deciles | <= 101 points / 10 bins | none; training job writes `models/<m>/curves.json` (archived with runs, `RUN_OUTPUT_PREFIXES` at `layout.py:75`) | 4 |

Grid points are ordinary entries of `comparison.json`, so they appear in the score plots with no
extra artifact.

### 4.3 Validation and test report (new kind `validation`, slice 2)

| Plot | Data | Artifact |
|---|---|---|
| Score per model: training validation vs test fold vs new file | scores | `comparison/test_evaluation.json`, `validations/<id>/validation.json`, `evaluations/<id>/holdout.json` |
| Best-F1 threshold hold-up | `ThresholdPoint`s | `thresholds.json` + `ValidationModelResult.at_validation_best_threshold` |
| Target rate, training vs new file | `target_rate`, `training_target_rate` | `holdout.json` |
| Row overlap | `RowOverlap` | `holdout.json`, `validation.json` |
| ROC / calibration on the new file | as 4.2 | none; validation job, slice 4 |

### 4.4 Free-form report (new kind `free_form`, slice 3)

**Labels (decision 10, settled by the owner's existing rule).** `AGENTS.md`: "Time series and
segmentation stay in free-form scripts; their metrics are labelled `self_reported`." In a
free-form report every value is shown `self_reported`:

- `report_metric` values: already `self_reported` (`main.py:68-72`).
- `write_metrics` / `report_engine_metric` values, stored `engine` (`main.py:74-78`,
  `sdk/results.py:18-26`): shown `self_reported` with the note "engine formula, script inputs".
  The inputs `y_true`, `y_pred` come from the script, and a script can call
  `report_engine_metric` directly with any value.
- SDK tables, including `backtest_table` output: `self_reported`, same note.
- `naive_baseline` (`main.py:65`): `self_reported`; the risk reads "fails the script's own
  seasonal-naive baseline (self_reported)".
- Only values from independent validation (`jobs/validation`, `validations/<id>/validation.json`)
  are shown `engine` and may be compared with managed scores.

No job or contract label changes: the report layer does the relabelling, in one function
`free_form_label(metric) -> "self_reported"` in `ml_engine/reporting/documents.py`, with a test
that a script calling `report_engine_metric` directly still shows `self_reported`.

Seen, outside this design: the chat path's `_ledger` reads the stored label
(`backend/agent/results.py:390`), so the chat answer can still print `engine` for a free-form SDK
metric. That is the same conflict with the owner rule in existing code; it is listed in section
13 for the owner, not changed here.

| Plot | Data | Source |
|---|---|---|
| Metrics bar, every bar labelled | `FreeFormResult.metrics` | `free_form/<run>/result.json` |
| Model vs seasonal-naive baseline | `metrics` + `naive_baseline` | `result.json` |
| Actual vs forecast, interval band, cutoff line, legend, line breaks on gaps | `series` table `forecast` | `free_form/<run>/tables/forecast.json` |
| Backtest metric by period (WAPE bars, signed bias bars) | `metric_table` from `backtest_table` | `tables/backtest.json` |
| Variant x period heatmap, delta vs baseline | `metric_table` | `tables/<name>.json` |
| Daily error over the backtest window | `series` table | `tables/<name>.json` |

#### Free-form tables (SDK, slice 3)

Two strict kinds only. Anything else is refused.

| Kind | Shape | Caps | Reaches the model? |
|---|---|---|---|
| `series` | one `date` column (ISO `YYYY-MM-DD`) + up to 6 numeric columns (`actual`, `forecast`, `lower`, `upper`, `pred`, `error`) | <= 5,000 rows | **never** |
| `metric_table` | 1-2 key columns + up to 12 numeric columns; key cells match ISO period `^\d{4}-\d{2}(-\d{2})?$` or `^[A-Za-z0-9_.=-]{1,40}$` | <= 60 rows | numeric cells only, through the packet (5.3) |

- Numeric cells: finite floats or `null`. NaN and inf are refused at write and at read.
- Column names: `^[a-z0-9_]{1,40}$`. No free-form string cells at all.
- <= 10 tables per run, <= 256 KB per table object, unique names (a duplicate is refused).
- Table name: `layout.free_form_table(run_id, name)` validates `name` with
  `^[a-z0-9_]{1,40}$` (one segment), same pattern style as `_check_trigger_id`
  (`layout.py:636-639`). Tests: `"../x"`, `"a/b"`, `""`, 41 characters, upper case, `"x.json"`
  all raise `ValueError`.
- SDK: `ml_engine/sdk/results.py` gains `write_series(context, name, rows)` and
  `write_metric_table(context, name, key_columns, rows)`; `ml_engine/sdk/metrics.py` gains
  `wape`, `bias` and `backtest_table(y_true, y_pred, period)` (per-period WAPE, RMSE, bias,
  plus pooled WAPE). The job validates and writes them (fast feedback for the script author).

**The control plane is the boundary, not the job.** The script shares the job's process and
role, so it can write any bytes under `free_form/<run>/tables/`. On read, the reporting service:

1. Lists only names recorded in `FreeFormResult.tables` and re-validates each name.
2. Calls `store.stat(uri)` (`ml_engine/io/object_store.py:51`, `ObjectMetadata.size_bytes` at
   `:29-31`) and refuses an object over 256 KB **before** reading it.
3. Parses with a strict `FreeFormTable` contract (`StrictModel`, `extra="forbid"`), re-checks
   kind, row, column and cell caps, key-cell patterns and finite numbers.
4. A table that fails is not drawn and not sent anywhere. The report shows "table <name>
   refused: <reason>" (the name is shown only if it passed the name check).

## 5. Findings page (new kind `findings`, slice 5)

One per experiment (managed run, free-form run, or both). Modelled on
`forecast_jan2027_findings.md`: about one page, result first.

### 5.1 Sections

| Section | Deterministic part (code, from artifacts) | Model-written part |
|---|---|---|
| Result | Managed: best model, primary score as CV mean +/- std, test score when present, with label. Free-form: the run's **headline value with unit and interval** when the script declared one (`set_headline(context, name, value, unit, lower, upper, level)`, SDK, slice 3; e.g. "January 2027 total: 73,686 calls, 80% range 64,700 to 83,900, self_reported"); else its primary metric | 1-2 sentences, keys only |
| Method and setup | dataset rows/cols, sampled or not, target, problem type, split / CV scheme, folds, seed, features used / excluded, models tried, free-form run id + script hash, the cutoff dates | none |
| Metric definitions | one line per metric shown, from a fixed table in `ml_engine/reporting/findings.py`: WAPE = sum abs(actual - pred) / sum actual x 100, **pooled** over all rows unless the line says "mean of periods"; RMSE = sqrt(mean(e^2)); bias = (sum actual - sum pred) / sum actual x 100, positive means under-forecast (as `prophet_recursive_README.md:7`); when both pooled and mean-of-periods WAPE exist, both are shown (sample: 10.90 vs 11.00) | none |
| Evidence | CV per fold, test, validation; backtest by period; forecast chart; weak periods (top 3 by metric) | captions, keys only, optional |
| Numbers | free-form: the `metric_table`s the script wrote for the forecast window (e.g. weekly sums, weekday means), shown as tables; managed: none | none |
| Level check | free-form, when a `forecast` series and a headline exist: forecast mean per period vs actual mean of the last 14 and 28 days of the series, and ratios the script recorded with `write_metric_table(..., name="level_check")` (e.g. past-year January / December ratios). Code computes the 14/28-day means and the ratio forecast / recent in `ml_engine/reporting/derived.py` | none |
| Tested and did not help | models / variants worse than the best, with the gap and the noise verdict (decision 4) | the reason, keys only, when artifacts show one |
| Checks | leakage findings and risk, row overlap, environment differences, free-form leakage screen, naive baseline, **asserted cutoffs**: one row per backtest period from `record_cutoff(context, period, cutoff, train_max, horizon_start, horizon_end, n_train)` (SDK, slice 3), with code checking `train_max <= cutoff < horizon_start`; a period whose row fails or is missing is a red row | none |
| Risks | code-triggered: CV instability flag; open high-severity leakage; only `self_reported` metrics; no test fold; fails naive baseline; sampled EDA; threshold chosen and scored on the same fold; target rate shift; **best variant picked on the periods it is scored on** (raised when a free-form run reports several variants scored on the same periods and no `selection="nested"` table; shows the hindsight gap vs the baseline and, when present, the nested pick, as `prophet_tuning_review.md` 11.24 vs 10.49) | extra risks, keys only |
| Next steps | none | advisory list, labelled *Advisory* |
| Provenance | section 6 | none |
| Not checked | fixed list built by code from what is absent: e.g. "no independent validation run", "no test fold", "cutoffs not asserted", "PDF figures not proven", "prose verdicts not checked" | none |

Every verdict (best, beats baseline, inside noise, stable, no leak found) lives in the
deterministic part. The prose carries no verdict of its own (5.3 rule 6).

### 5.2 Derived numbers

Gaps vs best, ratios vs baseline, deltas vs naive, wins N of M periods, pooled vs mean WAPE, level
means and ratios are computed in `ml_engine/reporting/derived.py` (pure, engine side), not in
`backend/services/`, so they are engine numbers. Each derived value gets its own key and records
its inputs' keys, and its label is the "weakest" of its inputs (`self_reported` if any input is).

### 5.3 Prose: the key method

1. **Packet.** `ml_engine/reporting/findings.py::build_packet(...)` returns
   `FindingsPacket {entities, values, sections}`:
   - `entities`: `{e1: {name, label}}`. `name` is the model / variant / metric name. Names from
     scripts are untrusted text: control characters removed, cut to 40 characters, and they never
     form part of a key.
   - `values`: `{key: {kind, value, unit, label, entity, decimals}}`. `key` is code-made,
     `^[a-z][a-z0-9_]{0,59}$` (for example `e2_wape_mean`, `e2_gap_vs_best`, `cutoff_date`,
     `n_folds`, `headline_total`). `kind` is one of `score`, `percent`, `signed_percent`, `count`,
     `date`, `ratio`, `wins`, `gap`.
   - Key cap: `MAX_PACKET_KEYS = 300`. Order of inclusion: headline, per-entity summary stats,
     derived values, then `metric_table` cells, until the cap; the page notes "N values not
     offered to the writer". Series tables never enter the packet. String cells never do.
     EDA category values never do.
2. **Packet hygiene** (`backend/services/findings.py`): the packet JSON goes through
   `scrub_sensitive` (`backend/agent/results.py:211`), then `apply_governance`
   (`backend/governance.py:64`), then a size cap (`MAX_PACKET_BYTES = 24_000`; over the cap,
   `metric_table` keys are dropped first). The packet is sent inside the same `untrusted_data`
   envelope the tools use (`results.py` `envelope`), because entity names are script text.
3. **Model call.** One fixed-prompt call through the existing `ReasoningClient`
   (`ml_engine/reasoning`, as `backend/services/reasoning.py:35` uses it) and the existing model
   setting. The prompt asks for JSON `{section: [sentences]}` where every number and every entity
   name is written as a placeholder: `{e2_wape_mean}`, `{e2}`. No digits.
4. **Fill** (`ml_engine/reporting/prose.py::fill_sentence`, pure). Placeholders match
   `\{([a-z][a-z0-9_]{0,59})\}`. Code replaces each with its own formatting: percent with one
   decimal and `%`; `signed_percent` always with a sign (`+0.4%`, `-1.7%`); counts with a
   thousands separator; dates as `24 Dec 2026`; the entity name escaped; and a label suffix
   `(self_reported)` after any value whose label is not `engine`.
5. **Mark, not remove.** A sentence is marked `[unverified]` (`UNVERIFIED_MARKER` text, same
   style as the chat) and kept when: (a) the template, with placeholders removed, still contains a
   digit (the same digit regex as `ml_engine/reasoning/numbers.py:29`); or (b) it cites an unknown
   key. A sentence matching the overclaim pair (advisory term + certainty word, as
   `narration.py:37-43`) is marked `[overclaim]`.
6. **No verdicts in prose.** A sentence that contains a verdict word (`_RANKING` list from
   `narration.py:44-48` plus `improve\w*`, `ahead`, `more accurate`, `less accurate`, `stable`,
   `no leak\w*`, `beats? the baseline`) is marked `[unverified]` unless the deterministic part
   already states that verdict for the same entities (code holds a set of `(verdict, entities)`
   pairs from 5.1 and checks the sentence's entity keys against it).
7. **No ranking across labels, on keys.** A sentence whose value keys (or entity keys) carry
   different labels (`engine` and `self_reported`) is not shown, and the page counts it ("1
   sentence compared values with different labels and was left out"). This follows the existing
   chat precedent that drops such ranking sentences (`narration.py:237-240`). Test:
   `{e1_wape_mean} is lower than {e3_wape_mean}` with labels `self_reported` / `engine` is left
   out; the same with two `self_reported` keys is kept.
8. **The page says so.** Under the prose: "Written by a model. Only its numbers are checked: each
   one is filled in by code from the engine's results. Verdicts are in the tables above."
9. Without a model, or when the call fails or returns bad JSON, the page builds with every
   deterministic part and says "no written summary".

Why keys: the review's probe of `verify_narration` (review M1 table) shows swapped and
misattributed numbers passing, signs ignored (`narration.py:35` reads digits only), collisions
growing with the ledger, true sentences with dates, separators or "k" marked, and decimal commas
unsupported. With keys, each number is bound to its owner and formatted by code, so those cases do
not arise, and Russian prose (decimal comma) costs only a formatter switch.

### 5.4 Where the verifier lives (S11)

- `ml_engine/reporting/prose.py` (new, engine, pure): `fill_sentence`, the digit check, the
  verdict-word check, the label rule. It imports nothing from `backend`. It reuses the digit
  regex from `ml_engine/reasoning/numbers.py:29` by import.
- `ml_engine/reporting/findings.py` (new): `build_packet`, deterministic sections, and the page
  builder that takes already-filled `ProseSentence {text, status, keys}`.
- `ml_engine/reporting/derived.py` (new): derived numbers (5.2).
- `backend/services/findings.py` (new): reads artifacts, calls `build_packet`, packet hygiene,
  model call, calls `prose.fill_sentence`, writes the report.
- Decision on the import: `backend/services/findings.py` imports `scrub_sensitive` and
  `ScrubContext` from `backend/agent/results.py`. That module imports only the standard library,
  `backend.governance` and `ml_engine.contracts.agent` (`results.py:13-26`), so no import cycle
  arises. This is the first `backend/services` -> `backend/agent` import; it is named in the
  slice 5 report. Rejected: moving `scrub_sensitive` to a neutral module now (a refactor nobody
  asked for; can be done later without changing behaviour).
- `NumberLedger` / `verify_narration` / `_label_tokens` are not changed and not made public.

## 6. Scripts and reproducibility (Provenance section)

All deterministic.

- Managed run: experiment id, run id, `config/training_config.json` and
  `config/experiment_config.json` refs plus sha256, dataset etag /
  `FoldAssignment.dataset_fingerprint`, seed, CV scheme, image shown as **name and digest without
  the registry host** (`training_image_uri` holds the ECR host with the account id; the agent
  scrubber rewrites `s3://` and credentials only, `results.py:177-192`, and MCP scrubs nothing),
  pip freeze ref, `generated_at` of each source artifact.
- Free-form run: run id, `content_hash`, script revision, sdk version, instance type, spot used /
  interrupted, data-context answers, table refs. From `request.json` (`ApprovedScript`,
  `contracts/free_form.py:77-90`): `approved_by`, `approved_at`, `entry_module`,
  `entry_function`. `image_digest`, `pip_freeze_uri`, `logs_uri` (`free_form.py:188-191`) are
  shown only when set; today no code sets them, so the page says "not recorded".
- Output files: file names the script saved (decision 3, no images shown), each downloadable
  through the existing `POST /experiments/{id}/download-link` (`routes/reports.py:65-75`, scoped
  to the experiment prefix).
- Script text: shown in the HTML only, in a collapsed block (cap 50 KB; larger shows the first
  50 KB and says so), with the hash; code checks that the hash of the bytes shown equals
  `result.json.content_hash` (mismatch is a red row in Checks). The script text is **not** put in
  the `Report` JSON: the JSON holds the ref and the hash only. So tool reads never carry 50 KB of
  code that trips the injection patterns (`results.py:102-115`, e.g. `\bapprove\b` at `:110`) and
  never carry a hard-coded secret to the model. The HTML is owner-only through the owner checks
  of section 8.
- No signed URL is stored in a report or shown to the model.
- "How to rerun": free-form, "approve script hash X again"; managed, "retrain with config hash Y".

## 7. Checks section and review snapshot (slice 6)

### 7.1 Cross-artifact self-check (always)

Only checks that compare two different artifacts, on typed values (report rows are `_fmt`
strings, `documents.py:19-24`, so checks read the typed sources, never the rendered rows):

| Check | Left | Right |
|---|---|---|
| Comparison score vs model metadata | `comparison.json` entry | `models/<m>/metadata.json` |
| CV mean vs folds | `cv.metrics[primary].mean` | mean of `cv.primary_fold_values` |
| Test evaluation vs comparison | `test_evaluation.json` | `comparison.json` entry |
| Script hash | sha256 of `layout.free_form_script(run)` bytes | `result.json.content_hash` |
| Table totals vs series | a `metric_table` total the script declared (e.g. weekly sums) | the sum of the matching `series` rows |
| Pooled metric vs per-period | pooled WAPE from `backtest_table` | recomputed from the series when present |
| Prose counts | sentences verified / unverified / left out | from 5.3 |

Output: a "check / left / right / ok" table like `prophet_tuning_review.md` "Summary vs CSV".
Dropped from revision 1: "headline equals artifact value" (it re-reads what the builder just
copied).

### 7.2 Agent review snapshot (only when a team ran)

- `TeamVerdict` holds `claim_id`, not the claim (`ml_engine/contracts/agent.py:390-394`). The
  claim text is `TeamClaim.text` in the worker's `TeamReport` (`:375-387`). The snapshot joins
  them on `(worker_id, claim_id)`; a verdict without its claim shows "claim text not found".
- Claim text, critic notes and the strongest objection are model-written: escaped, their
  `unverified_numbers` (`agent.py:381-382`) marked, and the whole part labelled *Advisory*.
- `ReportingService` has no session store (`backend/services/reporting.py:45-52`) and a REST call
  has no session. So only the agent tool passes the snapshot in:
  `generate_report(kind="findings", ...)` in `tools_reports.py` builds it from the **calling
  session** and passes it to the service. REST and MCP reports have no agent part.
- Session choice: the calling session only, even when several sessions link the same experiment.
  It is the only one whose owner check has passed in that call. The snapshot records its session
  id.
- Stored at `reports/review_snapshot.json` (new `layout.report_review_snapshot()`), scrubbed, no
  `packet` field.

## 8. Access: owner checks on report reads (slice 1)

- REST `_get_report` (`backend/api/routes/reports.py:55-62`): add `who = principal(container,
  request)` and `require_owner(container, who, experiment_id)`, as the POST does at `:33-34`.
- MCP `get_report` (`mcp_server/server.py:825-827`): add `user: str | None = None`, `who =
  principal(user)`, `authorizer.require_owner(who, experiment_id)`, as `generate_report` does at
  `:802-805`.
- Tests: a foreign user gets 403 from the REST GET (pattern: `tests/mcp/test_api_training.py:287`
  ownership 403 test) and an authorization error from MCP `get_report`
  (`tests/mcp/test_mcp_reporting.py`). The owner still reads.
- Not checked: how `require_owner` behaves under the dev identity, so how open the read is today.

## 9. Report kind dispatch (slice 3, the first new kind)

Today the route (`routes/reports.py:35-39`), the agent tool (`tools_reports.py:23`, `:66-69`) and
MCP (`server.py:806-809`) each dispatch `eda` / else. Slice 3 adds one table in
`backend/services/reporting.py`:

```python
REPORT_BUILDERS = {
    ReportKind.EDA: ReportingService.build_eda_report,
    ReportKind.MODEL_COMPARISON: ReportingService.build_comparison_report,
    ReportKind.FREE_FORM: ReportingService.build_free_form_report,   # slice 3
    # FINDINGS (slice 5), VALIDATION (slice 2) are added here only
}
```

and `ReportingService.build(experiment_id, kind, **extra)`. All three surfaces call it. An
unknown kind (POST body, GET query, MCP argument) gives a 400 `ValidationError`, not the
`ValueError` from `ReportKind(kind)` (`routes/reports.py:59`). The agent `ReportKindArg` literal
is derived from the same enum values. Free-form reports take a `run_id` argument.

## 10. Build slices (order 1, 3, 5, 6, 2, 4)

Each slice: tests written first and seen failing, offline only, targeted pytest files one process
at a time, `ruff check`. Every new engine file is added to `NEW` in
`scripts/inherited_manifest.py` (`:154`) and the manifest regenerated, or
`tests/test_inherited_manifest.py:24-29` fails. Sizes are rough (code + tests).

**Slice 1: SVG plots from existing artifacts, owner checks on reads.** No job change.
- Files: `ml_engine/reporting/plots.py` (new: bar, error-bar, dot; allowlist writer),
  `ml_engine/reporting/documents.py` (figure builders for EDA: missing %, target distribution,
  associations, numeric spread; comparison: scores with CV std, per-fold dots, importance),
  `ml_engine/reporting/render.py` (`render_html(report, figures=())`),
  `ml_engine/contracts/report.py` (`figure_titles`), `backend/services/reporting.py` (pass figures
  to render), `backend/api/routes/reports.py` and `mcp_server/server.py` (owner check, section 8),
  `scripts/inherited_manifest.py` + `tests/inherited_manifest.json` (`plots.py` in `NEW`).
- Tests, extending existing files: `tests/ml_engine/test_reporting.py` (plots: same input -> same
  bytes; SVG parses and stays in the allowlist; hostile labels; NaN / inf / None skipped; "N more
  not shown"; 200 KB and 30-figure caps; bytes equal with `\n` only, so Windows and Linux match),
  `tests/ml_engine/test_reporting_documents.py` (figures present, values equal artifact values;
  HTML with no figures unchanged byte for byte; old report JSON without `figure_titles` loads),
  `tests/mcp/test_mcp_reporting.py` (MCP `get_report` has no `svg`; owner check),
  `tests/mcp/test_api_training.py` (REST GET 403 for a foreign user), an opt-in WeasyPrint render
  test in `tests/ml_engine/test_reporting.py` skipped when WeasyPrint is absent.
- Size: about 300 + 300.

**Slice 3: free-form report and SDK tables.**
- Files: `ml_engine/sdk/results.py` (`write_series`, `write_metric_table`, `set_headline`,
  `record_cutoff`), `ml_engine/sdk/metrics.py` (`wape`, `bias`, `backtest_table`),
  `ml_engine/contracts/free_form.py` (`FreeFormTable`, `FreeFormResult.tables` refs, headline,
  cutoffs; additive), `ml_engine/io/layout.py` (`free_form_table` with name check),
  `jobs/free_form/main.py` (validate and write), `ml_engine/reporting/documents.py`
  (`build_free_form_report`, `free_form_label`), `ml_engine/reporting/plots.py` (line, band, date
  axis, cutoff, legend, period bars, heatmap), `backend/services/reporting.py` (read-side
  re-check, `REPORT_BUILDERS`), `ml_engine/contracts/report.py` (`ReportKind.FREE_FORM`), routes,
  agent tool, MCP tool; manifest entries for each inherited file touched (`ADAPTED`, `:24`).
- Tests: `tests/ml_engine/test_reporting.py` and `test_reporting_documents.py` (forecast chart
  from a fixture series; line breaks on a missing date; spike survives bucketing; labels all
  `self_reported` with the note); `tests/agent/test_tools_reports_free_form.py` (tool view has no
  series values and no script text; unknown kind -> 400); SDK and job tests next to the existing
  free-form job tests: caps refused at write; a table written straight to S3 past the caps is
  refused on read without being read (size) or after parse (rows); NaN / inf cells refused;
  duplicate names refused; `"../x"` and the other bad names raise; a script calling
  `report_engine_metric` directly shows `self_reported`; `backtest_table` equals a hand-computed
  example, including pooled vs mean WAPE and the bias sign.
- Size: about 550 + 450.

**Slice 5: findings page.**
- Files: `ml_engine/reporting/findings.py`, `prose.py`, `derived.py` (new; manifest `NEW`),
  `ml_engine/contracts/report.py` (`ReportKind.FINDINGS`, `ProseSentence`),
  `backend/services/findings.py` (new), `render.py` (marked-sentence style, "written by a model"
  note), `REPORT_BUILDERS`, tool, routes, MCP.
- Tests (fake model): digit left in a template -> `[unverified]` and kept; unknown key ->
  `[unverified]`; swapped entity keys print the right owner's number; negative bias printed with
  its sign; dates and thousands separators formatted by code; ranking across labels left out and
  counted; verdict word without a matching deterministic verdict -> `[unverified]`; overclaim
  marked; packet capped at 300 keys and 24 KB; packet has no series, no string cells, no URI, no
  `top_values`; hostile entity name escaped and never in a key; model failure -> page without
  prose; derived gap equals hand computation.
- Size: about 550 + 500.

**Slice 6: checks section and review snapshot.**
- Files: `ml_engine/reporting/checks.py` (new; manifest `NEW`), `layout.py`
  (`report_review_snapshot`), `backend/agent/tools_reports.py` (build snapshot from the calling
  session), `backend/services/reporting.py` (accept it), `render.py`.
- Tests: each cross-artifact check flags a tampered right side; snapshot joins claim text; a
  verdict with a missing claim; snapshot has no `packet`; no team -> no agent part; two sessions
  linked to one experiment -> only the calling session's snapshot; REST report has no agent part.
- Size: about 300 + 300.

**Slice 2: validation report kind, threshold and train-vs-validation plots, curves, heatmap.**
- Files: `documents.py` (`build_validation_report`), `plots.py` (curve, confusion heatmap),
  `contracts/report.py` (`ReportKind.VALIDATION`), `REPORT_BUILDERS`, routes, tool, MCP.
- Tests: builder values vs fixtures; confusion matrix only for classification; route, tool and
  MCP accept the kind.
- Size: about 300 + 250.

**Slice 4: engine curve and EDA aggregates (jobs).**
- Files: `jobs/training` (`models/<m>/curves.json`), `jobs/validation` (`curves.json` per
  version), `jobs/profiling/main.py` (histogram, correlations, time profile),
  `ml_engine/contracts/eda.py` (additive fields), `layout.py`. `ml_engine/contracts/eda.py` and
  `jobs/profiling/main.py` are hash-pinned unchanged files (`tests/inherited_manifest.json:31,37`);
  they move to `ADAPTED` with the manifest regenerated.
- The free-form job also calls the profiler (`jobs/free_form/main.py:162`), so the new aggregates
  get an off switch there (argument, default off for free-form), or every free-form run pays for
  them.
- Tests: curve points bounded and monotone; histogram merges small bins; old `eda.json` loads;
  free-form profiling skips the aggregates. Not checked: whether a test pins `eda.json` bytes.
- Size: about 500 + 400. Needs a real job run later to prove.

## 11. Decisions for the owner

| # | Decision | Default (status) |
|---|---|---|
| 1 | Who writes the findings prose | One fixed-prompt call in the findings service from the packet; the model returns keys and code fills the numbers (5.3). Reuses the reasoning client and governance path. |
| 2 | Is that call costly | Not costly, counted in session spend when the agent triggers it; same class as `interpret_results` (`tools_reports.py:122-137`). Not checked: whether the estimate guard can price it. |
| 3 | Show images a script saved itself | No. File names only, downloadable through the existing link. |
| 4 | Noise band for "did not help" | Managed: the **larger CV std of the two models compared**. Free-form: no verdict; show the gap and wins N of M periods. |
| 5 | Language of prose | **English first.** Russian after the key method ships (the formatter then writes decimal commas). |
| 6 | Agent review in reports | Yes, *Advisory*, only when a team ran, passed in by the agent tool from the calling session (7.2). |
| 7 | PNG export | None now. |
| 8 | Smallest histogram bin | 5 rows. |
| 9 | Install WeasyPrint in the server image | **Not yet.** First the opt-in test proves one SVG figure in a PDF; then add `reports` and pango to `Dockerfile:36`. |
| 10 | Label of free-form SDK metrics and backtest tables | **`self_reported`**, note "engine formula, script inputs". Settled by the owner's existing rule in `AGENTS.md` ("their metrics are labelled `self_reported`"). |

## 12. Corrected premises (from the review, re-checked)

| Revision 1 claim | Now | Evidence |
|---|---|---|
| Nobody passes `narrative=` | true, also for MCP | `routes/reports.py:36-39`, `tools_reports.py:66-69`, `server.py:806-809`; only `test_reporting_documents.py:214-221` |
| `get_report` drops `rows` | true for the agent tool only | `results.py:61`, `:419` |
| "The model already never sees report table rows" | false for MCP, which returns the whole report | `server.py:825-827` |
| Report numbers are strings, miss the ledger | true | `documents.py:19-24` |
| WeasyPrint optional, not installed | true, and not in the server image | `pyproject.toml:35`, `Dockerfile:36` |
| WeasyPrint renders inline SVG | unproven; opt-in test first | 3.3 |
| Confusion matrix "not checked" | filled for classification, summed over CV folds, `None` for regression | `evaluator.py:180-185` |
| Grid results "not checked" | each grid point is a comparison entry | `experiments.py:837` |
| `TeamVerdict` holds the claim | false: `claim_id` only; text in `TeamClaim` | `agent.py:375-394` |
| Free-form `image_digest`, `pip_freeze_uri`, `logs_uri` | fields exist, never set | `free_form.py:188-191` |
| `approved_by`, `approved_at`, `entry_module` in `result.json` | false: on `ApprovedScript` in `request.json` | `free_form.py:77-90` |
| `backtest_table` output labelled `engine` | changed to `self_reported` | `AGENTS.md` owner decision; `main.py:74-78` |
| Bias = mean of `(actual - pred) / actual` | changed to `(sum actual - sum pred) / sum actual` | `prophet_recursive_README.md:7` |
| "The job refuses anything bigger" is enough | false; control plane re-checks on read | `main.py:206-240` (same process) |

## 13. Not checked, and seen outside this design

- No pytest, no ruff, no WeasyPrint run. The manifest failure (S1-1) is read from test code.
- `require_owner` under the dev identity; the web UI's use of `/reports`.
- `jobs/training`, `jobs/validation`, the profiler internals (slice 4 data claims).
- Whether the estimate guard can price the findings call.
- Whether any test pins `eda.json` bytes.
- Outside this design, for the owner: the chat path labels free-form SDK metrics `engine`
  (`results.py:390` reads the stored label; `sdk/results.py:3-12` stores `engine`), which
  conflicts with the owner rule for time series. Not changed here.

Risk: the read-side table checks and the key method are the two safety boundaries of slices 3
and 5; both are tested offline only until a real free-form run.

## 14. Review response

| Review item | Response | Where |
|---|---|---|
| M1 number check cannot carry the prose | adopted: key method, 300-key cap, label rule on keys, verdicts deterministic, page note | 5.3, 5.1 |
| M1 derived numbers in engine | adopted | 5.2 (`ml_engine/reporting/derived.py`) |
| M1 / S11 where the verifier lives | adopted, decided: `ml_engine/reporting/prose.py`; one services -> agent import for `scrub_sensitive` | 5.4 |
| M1 no-number claims pass | adopted, changed: verdict-word check against deterministic verdicts | 5.3 rule 6 |
| M2.1 control-plane re-check on read | adopted (stat size before read, strict contract, caps) | 4.4 "control plane is the boundary" |
| M2.2 only small numeric `metric_table` to the model | adopted (60 rows, numeric cells, key pattern; series and strings never) | 4.4 table, 5.3 rule 1 |
| M2.3 table name rule with `../` test | adopted (`^[a-z0-9_]{1,40}$` in `layout.free_form_table`) | 4.4, slice 3 tests |
| M2.4 scrub, governance, size cap; metric names untrusted | adopted | 5.3 rules 1-2 |
| M2 caps 20 x 5,000 x 20 with strings | changed: 10 tables, two kinds, no string cells, 256 KB | 4.4 |
| M3 backtest table label | adopted: `self_reported`, note, decision 10 by owner rule | 4.4, 11 |
| M3 `report_engine_metric` callable by scripts | adopted: report relabels; test | 4.4, slice 3 tests |
| M3 `naive_baseline` has no label | adopted: shown `self_reported` | 4.4 |
| M4 owner check on REST and MCP reads, slice 1 | adopted | 8, slice 1 |
| S1-1 manifest entries for new engine files | adopted | 10 (all slices) |
| S1-2 SVG out of the Report JSON | adopted (figures beside the report) | 3.4 |
| S1-3 only bar, error-bar, dot in slice 1 | adopted | 3.2, 4.1-4.2, slice 1 |
| S1-4 real test paths | adopted | 10 |
| S2 SVG allowlist and parse test | adopted | 3.3 |
| S3 WeasyPrint unproven | adopted: opt-in render test, no image change yet | 3.3, decision 9 |
| S4 script text out of tool JSON | adopted: ref and hash only in JSON; owner-only HTML | 6 |
| S5 image without registry host | adopted | 6 |
| S6 snapshot joins `TeamClaim.text`, passed in by the agent tool, session rule | adopted: calling session only | 7.2 |
| S7 EDA category values out of the packet | adopted | 4.1, 5.3 rule 1 |
| S8 order 1, 3, 5, 6, 2, 4 | adopted | 10 |
| S9 one kind-to-builder table, 4xx for unknown kinds | adopted, in slice 3 (the first slice adding a kind in the new order) | 9 |
| S10 cross-artifact checks only | adopted; headline re-read dropped; typed values | 7.1 |
| S11 services -> agent import | adopted, decided | 5.4 |
| S12 slice 4 inherited files and profiler cost | adopted (`ADAPTED`, off switch for free-form) | slice 4 |
| S13 missing tests | adopted (each listed test placed in its slice) | 10 |
| S14 rollback note | adopted | 3.4 |
| Nit: `narrative=` also not in MCP | adopted | 1, 12 |
| Nit: bias formula | adopted | 5.1, 12 |
| Nit: derived numbers in `ml_engine/reporting/` | adopted | 5.2 |
| Nit: numbers inside `summary` / `notes` strings and captions are unverified in chat | adopted: captions hold no numbers except counts; existing summaries unchanged | 3.4 |
| Nit: S3 objects without content type | adopted as is (kept) | 1 |
| Premises table | adopted, re-checked | 12 |
| Platform rules table | adopted (gaps closed by M1, M2, S1-1, S5) | 4.4, 5.3, 6, 10 |
| Decision 1 | changed per review (keys) | 11 |
| Decision 4 | changed to review default | 11 |
| Decision 5 | changed to review default | 11 |
| Decision 9 | changed to review default | 11 |
| Decision 10 (new) | adopted, settled by owner rule | 11 |
| Decisions 2, 3, 6, 7, 8 | kept (review agrees) | 11 |
| Sample: forecast headline with value, unit, interval | adopted (`set_headline`) | 5.1 Result |
| Sample: numbers block | adopted (Numbers section from `metric_table`s) | 5.1 |
| Sample: level check | adopted (14/28-day means in `derived.py`, script ratios) | 5.1 |
| Sample: asserted cutoff checks | adopted (`record_cutoff`, code check per period) | 5.1 Checks |
| Sample: hindsight vs honest selection | adopted (risk with hindsight gap and nested pick) | 5.1 Risks |
| Sample: "not checked" line | adopted | 5.1 |
| Sample: metric definitions (pooled WAPE, bias sign) | adopted | 5.1 |
| Sample: chart line breaks on missing dates, legend, cutoff label, spike | adopted | 3.2 |
| Sample: output files downloadable | adopted | 6 |
| Rejected items | none rejected; one change of placement: S9's table lands in slice 3, not "the first time a kind is added" in the old order (slice 2), because slice 3 now comes first | 9 |
