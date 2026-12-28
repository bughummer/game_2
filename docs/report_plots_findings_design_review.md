# Review: report plots and findings page design

**Verdict: slice 1 is ready to build after four small edits to its text (S1-1 to S1-4 below).
Slices 3 and 5 are not ready: the free-form table path opens a raw-row channel to the model and
contradicts an owner decision (M2, M3), and the prose number check misses most of the cases the
design says it covers (M1).**

Reviewed: `docs/report_plots_findings_design.md` (2026-12-28), against the code at HEAD `726dffd`.
Review only. No source, test or doc file was changed. No AWS call. No pytest run. One read-only
Python probe of `verify_narration` was run (output in M1).

## Must-fix

### M1. The number check cannot carry the findings prose as designed (slice 5)

Design section 4, steps 3 to 7, reuses `NumberLedger` + `verify_narration` + `_label_tokens`.
The check matches a number in the text against any number in the ledger, by value only
(`backend/agent/narration.py:70-86`, regex at `:35`). I fed it a small packet and 17 sentences.
Packet: prophet WAPE 11.0 and ensemble WAPE 11.4 (both `self_reported`), xgb WAPE 12.3
(`engine`), bias -1.7, std 0.11, AUC 0.9123, totals 73686 and 2377.

| Case | Sentence | Result | Right? |
|---|---|---|---|
| Wrong number | "Mean WAPE is 12.0%." | unverified | yes |
| Derived number not in the packet | "Prophet beats XGB by 1.3 points." | unverified | yes |
| Rounded | "AUC is 0.91." | verified | yes |
| Swapped owners | "The ensemble WAPE is 11.0% and prophet 11.4%." | verified | **no** |
| Wrong owner | "XGB WAPE is 11.0%." | verified, labelled `self_reported` | **no** |
| Coarse rounding | "AUC is about 0.9." | verified | weak: 0.9 matches 0.85 to 0.95 |
| Integer percent | "WAPE is 11%." | verified | weak: matches 11.0, 11.4 and std 0.11 |
| Fraction for a percent | "WAPE is 0.11." | verified (hits std 0.11) | **no** |
| Negative value, correct | "December bias was -1.7%." | unverified | **no** (true sentence marked) |
| Sign dropped | "December bias was 1.7%." | unverified | by luck: `-0.4%` would pass against `+0.4` |
| Thousands separator | "January 2027 total is 73,686 calls." | unverified (`2027`, `73`, `686`) | **no** |
| k suffix | "The 80% range is 64.7k to 83.9k." | unverified | **no** |
| Date | "Trained to 24 Dec 2026 with 5 folds." | unverified (`24`, `2026`) | **no** |
| No number | "Prophet is clearly better than XGB." | verified | **no** |
| Rank across labels | "Prophet at 11.0 is lower than XGB at 12.3." | verified, labels added | **no** |

What it misses, by cause:

1. **No binding of a number to its owner.** Any value in the packet verifies any claim. Swapped
   and misattributed numbers pass.
2. **The sign is never read.** The regex takes digits only (`narration.py:35`). A negative ledger
   value can never be cited, and a flipped sign passes when the positive value exists. Bias is a
   signed headline metric in every sample.
3. **Collisions grow with the packet.** A token with d decimals matches any ledger value in a
   window of 10^-d. A percent token is also tried as a fraction (`narration.py:79-85`). Section 4
   step 1 puts "tables" in the packet. One free-form table may hold 5,000 x 20 numbers
   (design line 153). With that ledger nearly every one-decimal number verifies.
4. **True sentences get marked.** Dates, years, thousands separators and "k" fail. In
   `sample_reports/forecast_jan2027_findings.md`, 37 of 57 sentences carry numbers and 19 of those
   carry a date or year. A findings page in that style would be mostly `[unverified]`, so the mark
   stops meaning anything.
5. **Claims without a number always pass** (`narration.py:139`). "Better", "stable", "no leak",
   "beats the baseline" are unchecked. The overclaim regex only fires on a certainty word.
6. **The ranking rule in step 7 is not in the planned flow.** It lives inside
   `build_final_answer` (`narration.py:238`), not in `verify_narration`. It needs dicts with
   `comparable: false` (today only from `backend/services/free_form.py:371,393`), the entry's
   `name` or `run_id` in the sentence, and a word from `_RANKING` (`narration.py:44-48`). "Improves
   on", "ahead of", "more accurate", "from 12.3 to 11.0" are not in that list. The planned test
   list (slice 5) has no ranking test.
7. **Decimal commas.** Russian prose writes `11,0 %`, which reads as `11` and `0`. Decision 5
   offers a `language` argument that this check cannot support.

Recommended change: the model writes **keys, not digits**. The packet gives each value a key
(`wape_mean`, `gap_vs_best`, `cutoff_date`, `n_folds`). The model returns sentences with
`{wape_mean}` placeholders. Code fills them with its own formatting, sign, unit and label. A
sentence that still contains a digit is marked `[unverified]` with today's code. This binds each
number to its owner, removes rounding, sign, percent, date and locale cases, and satisfies "every
number shown comes from the engine" by construction. Also needed either way:

- Cap the prose ledger or key list (for example 300 values). Series tables never enter it.
- Enforce "no ranking across labels" in code on keys: a sentence may not cite keys with different
  labels. Add a test for it.
- State on the page that the prose is model-written and only its numbers are checked. Put every
  verdict (best, beats baseline, inside noise) in the deterministic part.

### M2. Free-form tables are a path for raw rows to reach the model (slice 3, then slice 5)

- Free-form scripts are model-written. The script runs in the job's own process
  (`jobs/free_form/main.py:206-240`, `exec` at `:224`).
- The design lets a script write 20 tables of 5,000 rows x 20 columns with strings up to 64
  characters (design line 153). That is enough to copy the dataset.
- Section 4 step 1 says the packet for the model call holds "tables" and "no rows". It does not
  say which tables or how large. For a daily series, the `forecast` table (date, actual) *is* the
  dataset's rows.
- "The job refuses anything bigger" is not a boundary. The script shares the process and the job
  role, so it can write any bytes to `free_form/<run>/tables/` itself.
- The table `name` comes from the script and becomes part of an S3 key
  (`layout.free_form_table(run_id, name)`). The design has no name rule. `ml_engine/io/layout.py:636`
  (`_check_trigger_id`) is the existing pattern for this.

Required in the design:

1. The control plane re-checks every table on read: object size before reading, strict contract,
   row, column and cell caps. A table that fails is not drawn and not sent anywhere.
2. Only `metric_table` kind reaches the model, with a small cap (for example 60 rows), numeric
   cells, and key columns that match a strict pattern (ISO period or `[A-Za-z0-9_.=-]{1,40}`).
   `series` tables never reach the model. Free-form string cells never reach the model.
3. `free_form_table` validates `name` (one segment, `[a-z0-9_]{1,40}`), with a `../` test.
4. The packet goes through `scrub_sensitive`, `apply_governance` and a size cap. Today those run
   only inside `shape_result` (`backend/agent/results.py:402-437`), which a direct call from
   `ReportingService` bypasses. Metric names are unbounded script strings
   (`jobs/free_form/main.py:68-72`) and must be treated as untrusted text.

### M3. `backtest_table` labelled `engine` conflicts with an owner decision (slice 3)

`AGENTS.md`, "Decisions made by the owner (do not change without asking)": "Time series and
segmentation stay in free-form scripts; their metrics are labelled `self_reported`." Design line
118 labels the backtest table `engine`. The inputs `y_true`, `y_pred` and `period` come from the
script, so only the formula is the engine's. Two related facts in the code:

- `FreeFormContext.report_engine_metric` is a public method (`jobs/free_form/main.py:74-78`). A
  script can call it directly and get the `engine` label for any value.
- `naive_baseline` is a plain attribute set by the script (`jobs/free_form/main.py:65`,
  `ml_engine/sdk/results.py:29-32`) and has no label at all. The design draws "Model vs
  seasonal-naive baseline" and raises a code-triggered risk "fails naive baseline" from it.

Required: ask the owner (make it decision 10) or label these `self_reported`. My default: keep
`self_reported`, print "engine formula, script inputs" as a note, and never rank a free-form value
against a managed score unless it came from independent validation (`jobs/validation`).

### M4. Report reads have no owner check (do it in slice 1; must be done before slice 3)

- REST: `_get_report` does not call `require_owner` (`backend/api/routes/reports.py:55-62`). The
  POST and the download link do (`:34`, `:70`).
- MCP: `get_report` has no `require_owner` either (`mcp_server/server.py:825-827`). The design
  did not see this one.
- Slice 1 adds no new exposure, because the plots show values the tables already show. Slice 3
  puts script source and series values in the report. The fix is two lines and two tests, so it
  belongs in slice 1.

## Should-fix

### Slice 1 text (small, needed for a clean first build)

- **S1-1. Manifest.** `ml_engine/reporting/plots.py` is a new engine file. It must be declared in
  `NEW` in `scripts/inherited_manifest.py` and the manifest regenerated, or
  `tests/test_inherited_manifest.py:24-29` fails. The design names the manifest only in slice 4.
  The same holds for `findings.py` (slice 5) and `checks.py` (slice 6).
- **S1-2. Keep SVG out of the `Report` JSON, or strip it in one shared place.** The design strips
  `figures[].svg` only in the agent tool (design line 158). The MCP `get_report`
  (`mcp_server/server.py:825-827`) and the REST GET would return it whole: up to 30 x 200 KB, into
  an MCP client model. Simplest: build figures beside the report and pass them only to
  `render_html`. The JSON then stays small and nothing needs stripping. If the SVG must stay in
  the JSON, add one `model_view()` used by both tools, and a test per surface.
- **S1-3. Build only bar, error-bar and dot in slice 1.** No existing artifact holds a series, and
  the first heatmaps arrive in slices 2 and 4. Line, band, date axis, cutoff marker and legend
  belong to slice 3. With axes, ticks, label cuts and caps, 250 lines for five chart kinds is
  optimistic.
- **S1-4. Test paths.** `tests/reporting/` and `tests/agent/test_tools_reports.py` do not exist.
  The report tests are `tests/ml_engine/test_reporting.py`,
  `tests/ml_engine/test_reporting_documents.py`, `tests/agent/test_tools_reports_free_form.py` and
  `tests/mcp/test_mcp_reporting.py`. Extend those.

### Safety

- **S2. SVG writer rules.** `html.escape` is right for text nodes and quoted attributes. The
  design should also fix: an allowlist of elements and attributes (no `script`, `style`,
  `foreignObject`, `href`, `xlink:href`, `on*`); no input string in an id, class, attribute name
  or CSS value; XML control characters removed; a label length cap as a number; numbers written
  with a fixed format from finite floats only. The test should parse the SVG and assert the
  allowlist, and feed `"`, `'`, `&`, `]]>`, control characters and a 10,000-character label, not
  only `<script>`. The existing escape test is
  `tests/ml_engine/test_reporting_documents.py:232-237`.
- **S3. "WeasyPrint renders inline SVG" is not proven.** It is not installed in `.venv`, and the
  server image does not install it: `Dockerfile:36` installs `backend,mcp,cli,models,dictionary`,
  not `reports`, and no pango. Older WeasyPrint did not support inline SVG at all
  ([issue #75](https://github.com/Kozea/WeasyPrint/issues/75),
  [#832](https://github.com/Kozea/WeasyPrint/issues/832)). Support came with the later rewrite, and
  SVG text problems are reported after it
  ([#1345](https://github.com/Kozea/WeasyPrint/issues/1345),
  [#2234](https://github.com/Kozea/WeasyPrint/issues/2234)). `pyproject.toml:35` pins `>=62`. Use
  presentation attributes only, set `width`, `height` and `viewBox`, and add an opt-in test that
  renders one figure to PDF when WeasyPrint is present.
- **S4. Script shown inline.** Escaping covers the HTML. Keep the script text out of the JSON that
  tools return (ref and hash only): 50 KB of code would trip the injection flag on words such as
  "approve" (`backend/agent/results.py:102-115`, pattern at `:110`) on every read. A script may hold a hard-coded
  secret, so this block is owner-only content and depends on M4.
- **S5. Provenance fields.** `training_image_uri` is an ECR URI with the account id. The agent
  scrubber rewrites `s3://` only (`backend/agent/results.py:177-208`), and MCP scrubs nothing.
  Show image name and digest without the registry host.
- **S6. Review snapshot.** `TeamVerdict` has `claim_id`, not the claim text
  (`ml_engine/contracts/agent.py:390-394`). The text is `TeamClaim.text` in the worker's
  `TeamReport` (`:375-387`), so the snapshot must join the two. Claim text, critic notes and the
  objection are model-written: render them escaped, marked with their `unverified_numbers`, and
  labelled Advisory. `ReportingService` has no session store (`backend/services/reporting.py:46-52`)
  and a REST call has no session, so the agent tool must pass the snapshot in. The design must say
  which session is used when several are linked to one experiment.
- **S7. EDA category values.** "Top categories per column" prints raw cell values
  (`ml_engine/contracts/eda.py:51-58`). That is fine for the owner's HTML. They must not enter the
  findings packet except through governance (`backend/governance.py:64`).

### Slices and order

- **S8. Order.** The owner asked for the spirit of the samples: a forecast chart, backtest tables
  and a findings page. Those are slices 3 and 5 of 6. Suggested order: 1, 3, 5, 6, 2, 4. Slice 4
  (job changes, needs a real run to prove) is the least tied to the ask.
- **S9. Kind dispatch will bounce.** Slices 2, 3 and 5 each add a report kind in four places: the
  route (`backend/api/routes/reports.py:35-39`, where anything that is not `eda` builds the
  comparison report), the agent tool literal (`backend/agent/tools_reports.py:23`), the MCP tool
  (`mcp_server/server.py:801-810`, absent from every slice) and the service. Make one
  kind-to-builder table the first time a kind is added. An unknown kind should give a 4xx, not
  the `ValueError` from `ReportKind(kind)` at `routes/reports.py:59`.
- **S10. Slice 6 self-check is partly a tautology.** "Headline equals artifact value" re-reads
  the artifact the builder just copied. Keep only cross-artifact checks: comparison vs
  `models/<m>/metadata.json`, CV mean vs fold values, test evaluation vs comparison, script bytes
  vs `content_hash`, table totals vs the series they summarise. Report rows are strings from
  `_fmt` (`ml_engine/reporting/documents.py:19-24`), so checks must compare typed values.
- **S11. First `backend/services` to `backend/agent` import.** No file in `backend/services`
  imports `backend.agent` today (only `backend/api/routes/agent.py:19` does). Slice 5 adds one.
  The rule is already mirrored from `ml_engine/reasoning/numbers.py`, so the verifier could live
  in a neutral module. Decide before slice 5.
- **S12. Slice 4 inherited files.** `ml_engine/contracts/eda.py` and `jobs/profiling/main.py` are
  hash-pinned unchanged files (`tests/inherited_manifest.json:31,37`). They move to `ADAPTED`. The
  histogram and correlation code will sit in the profiler, which the free-form job also calls
  (`jobs/free_form/main.py:162`), so every free-form run pays for it unless it is switched off
  there.
- **S13. Missing tests.** An old report JSON without `figures` still loads. HTML with no figures
  is unchanged. MCP `get_report`. "N more not shown" caps. SVG bytes equal on Windows and Linux.
  Slice 3: a script calling `report_engine_metric` directly, NaN and inf cells, duplicate table
  names, a table written past the caps straight to S3. Slice 5: swapped numbers, negative
  numbers, ranking across labels. Slice 6: a snapshot when two sessions link one experiment.
- **S14. Rollback.** `StrictModel` forbids extra fields (`ml_engine/contracts/common.py:11`), so
  older code cannot read a report with `figures`. Reports can be regenerated, so the risk is low.
  Say so in the design.

## Nits

- Design line 33 ("nobody passes `narrative=`") is true for `backend/` and also for
  `mcp_server/server.py:806-809`. Only `tests/ml_engine/test_reporting_documents.py:214-221` passes it.
- Design line 267: the bias formula should be `(sum actual - sum pred) / sum actual`, as in
  `sample_reports/prophet_recursive_README.md`, not a mean of per-row ratios.
- Derived numbers (gaps, ratios, wins N of M) should be computed in `ml_engine/reporting/`, not
  in `backend/services/findings.py`, so they count as engine numbers.
- The agent already sees numbers inside `summary` and `notes` strings of a report (for example
  the headline at `documents.py:258-270`). They are strings, so quoting them in chat is marked
  unverified. Figure captions will behave the same way.
- S3 objects are written without a content type (`ml_engine/io/s3.py:133`), so the HTML report
  downloads as a file. Fine, and it keeps the report out of the app's origin.

## Wrong or unproven premises (question 1)

| Claim in the design | Finding | Evidence |
|---|---|---|
| Nobody passes `narrative=` | True | `routes/reports.py:36-39`, `tools_reports.py:66-69`, `mcp_server/server.py:806-809` |
| `get_report` drops `rows` | True for the agent tool | `results.py:61`, `:232-247`, `:419` |
| "The model already never sees report table rows" | False for the MCP tool, which returns the whole report | `mcp_server/server.py:825-827` |
| Report numbers are strings and miss the ledger | True | `documents.py:19-24`, `results.py:376` |
| `matplotlib`, `plotly` in `.venv`, not declared | True | `.venv` has 3.11.2 and 7.1.0; no match in `pyproject.toml` |
| WeasyPrint is an optional extra, not installed | True, and also not in the server image | `pyproject.toml:35`, `Dockerfile:36` |
| `confusion_matrix`: "not checked" | It is filled for classification, summed over folds in CV, `None` for regression | `ml_engine/evaluation/evaluator.py:181-185`, `tests/jobs/test_training_cv.py:152-153`, `:569` |
| Grid results storage: "not checked" | Each grid point is its own model spec and ranks as its own entry in `comparison.json`. There is no separate grid artifact | `backend/services/experiments.py:837`, `tests/inherited_manifest.json:7` |
| `_ledger` reads the sibling `label` | True | `results.py:390` |
| WeasyPrint renders inline SVG | Unproven here | S3 |
| Reviewer `TeamVerdict` holds the claim | False: it holds `claim_id` | `contracts/agent.py:390-394` |
| Free-form provenance: `image_digest`, `pip_freeze_uri`, `logs_uri` | The fields exist but no code sets them, so they are always empty | only `contracts/free_form.py:188-191` matches in `backend/`, `jobs/`, `ml_engine/` |
| Free-form provenance: `approved_by`, `approved_at`, `entry_module` | They are on `ApprovedScript` in `request.json`, not in `result.json` | `contracts/free_form.py` (`ApprovedScript`, `FreeFormRequest`) |
| Slice 1 data exists in `eda.json` and the comparison | True | `contracts/eda.py:39-44`, `:58`, `:77`, `:104`; `contracts/cv.py:224-225`; `documents.py:165-190` |

## Platform rules (question 4)

| Rule | Status | Note |
|---|---|---|
| Paths only in `layout.py` | OK with one gap | New helpers are planned there. Table name is not validated (M2). `models/<m>/curves.json` falls under `RUN_OUTPUT_PREFIXES` (`layout.py:75`), so runs archive it |
| Env only in `config.py` | OK | Limits are constants. The prose call must reuse the existing model setting |
| `ml_engine` imports nothing from `backend` | OK | Verifier stays in `backend`. See S11 for the new services-to-agent import |
| Inherited files and manifest | Gap | New files in slices 1, 5, 6 are not listed (S1-1). Slice 4 is covered but touches more files than it names (S12) |
| SageMaker-only compute | OK | Drawing and down-sampling small aggregates is formatting. All work on rows stays in jobs |
| Model never sees rows, URIs, credentials | Gap | M2, S5 |
| Numbers come from the engine | Gap | M1 |
| Free-form metrics for time series are `self_reported` | Conflict | M3 |

## The 9 owner decisions

| # | Decision | Verdict | My default |
|---|---|---|---|
| 1 | Who writes the prose | Agree, with a change | One fixed-prompt call, but the model returns keys and code fills the numbers (M1). Reuse the reasoning client and governance path |
| 2 | Is the call costly | Agree | Not costly, counted in session spend. Same class as `interpret_results` (`tools_reports.py:122-137`) |
| 3 | Show script-saved images | Agree | No. List file names only |
| 4 | Noise band | Change | Managed: the larger CV std of the two models compared, not only the best model's. Free-form: no verdict; show the gap and wins N of M periods |
| 5 | Language | Change | English only for now. Add Russian after the check handles decimal commas, or with keys (M1), where it is free |
| 6 | Agent review in reports | Agree | Advisory, only when a team ran, passed in by the agent tool (S6) |
| 7 | PNG export | Agree | None now |
| 8 | Smallest histogram bin | Agree | 5 rows |
| 9 | Install WeasyPrint | Change | Not yet. Prove one SVG figure in a PDF first (S3), then add `reports` and pango to `Dockerfile:36` |
| 10 (new) | Label of SDK backtest tables | Ask | `self_reported`, with the note "engine formula, script inputs" (M3) |

## What the samples have that the design missed (question 7)

- **The headline is the forecast, not a metric.** "January 2027 = 73,686 calls, 80% range 64.7k
  to 83.9k." The design's Result row offers the best model's score or a main metric. A free-form
  run needs a way to state its result value, unit and interval.
- **Numbers block.** Weekly sums and weekday means. Listed as a gap in section 1, absent from
  the page layout in section 4.
- **Level check.** Forecast level against the last 14 and 28 days and past-year ratios. Listed
  as a gap, never planned.
- **Asserted leak checks.** `prophet_recursive_leak_checks.log` has one line per month: cutoff,
  last train date, horizon. The design notes there is no "asserted cutoff" list and plans none. An
  SDK call that records each cutoff assert would fill the Checks section.
- **Hindsight against honest selection.** `prophet_tuning_review.md` separates the nested pick
  (11.24) from the best fixed setting seen in hindsight (10.49). The risk list has no "best
  variant picked on the periods it is scored on".
- **"Not checked" line.** Every sample review ends with what was not checked. The Checks section
  has no such line.
- **Metric definitions.** The samples state the WAPE formula, the bias sign and pooled vs mean of
  months (10.90 vs 11.00). The page needs one line per metric. The SDK has no WAPE or bias
  (`ml_engine/sdk/metrics.py:13-21`); the design adds them only inside `backtest_table`.
- **Chart details.** The sample chart has a gap between the cutoff and the first forecast day, so
  the line must break on missing dates. It also has a legend, a cutoff label and a spike of 10,000
  that must survive. The min/max bucket rule covers the spike.
- **Output files.** The samples name the forecast CSV. Decision 3 lists file names; say they can
  be downloaded through the existing download link.

Got right: result first, tested-and-did-not-help, variant by month table with the delta, the
recompute table, labelled metrics, the script hash.

## What I checked

- Read in full: `AGENTS.md`, the design, `ml_engine/contracts/report.py`,
  `ml_engine/reporting/documents.py`, `ml_engine/reporting/render.py`,
  `backend/services/reporting.py`, `backend/agent/tools_reports.py`, `backend/agent/narration.py`,
  `backend/agent/results.py`, `backend/api/routes/reports.py`, `backend/api/deps.py`,
  `ml_engine/contracts/free_form.py`, `jobs/free_form/main.py`, `ml_engine/sdk/results.py`,
  `ml_engine/sdk/metrics.py`, `ml_engine/reasoning/numbers.py`.
- Read in part: `ml_engine/io/layout.py` (all names), `ml_engine/contracts/eda.py`,
  `ml_engine/contracts/agent.py:372-457`, `ml_engine/evaluation/evaluator.py:150-197`,
  `mcp_server/server.py:792-831`, `backend/services/experiments.py:837-876`,
  `scripts/inherited_manifest.py:296-365`, `tests/test_inherited_manifest.py`,
  `tests/inherited_manifest.json`, `pyproject.toml`, `Dockerfile`.
- Samples: `forecast_jan2027_findings.md`, `forecast_jan2027_chart.png`,
  `prophet_ideas_summary.md` (first 60 lines), `prophet_tuning_review.md`,
  `prophet_recursive_README.md`, `prophet_recursive_leak_checks.log`.
- One read-only probe: `verify_narration` and `_label_tokens` on a hand-made packet and on the
  sample findings text (table in M1).

## What I did not check

- No pytest run and no `ruff`. The manifest test failure in S1-1 is read from the test code, not
  seen.
- WeasyPrint was not run. S3 rests on its issue tracker, not on a render.
- `jobs/training`, `jobs/validation`, `jobs/profiling` and the profiler were not read, so the
  slice 4 data claims (OOF scores for curves, histogram cost) are unverified.
- `contracts/validation.py`, `holdout.py`, `thresholds.py`, `explain.py`, `runs.py`: only that
  the named classes and fields exist, not their meaning.
- Whether a test pins `eda.json` bytes, which additive EDA fields in slice 4 would break.
- How `Authorizer.require_owner` behaves under the dev identity, so the real exposure of M4 today.
- The web UI. No page reads `/reports` in `backend/` or `mcp_server/` JavaScript that I found.
- Whether the estimate guard can price a findings call (decision 2 rests on the
  `interpret_results` precedent only).
- Sample files not opened: the CSVs, the Python scripts, the other review and summary files.
