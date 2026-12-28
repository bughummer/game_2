# Re-check: report plots and findings page design, revision 2

**Verdict: slice 1 is ready to build as written. Slice 3 is ready after small text edits (N4,
N5, N11, N12b, and one answer from N3). Slice 5 is not ready: the key method binds a number to
its key, but nothing binds the key to the words around it, so a wrong owner still prints (N1),
the verdict rule does not read direction (N2), and a small numeric table can still be raw rows
(N3).**

Checked: `docs/report_plots_findings_design.md` (revision 2) against
`docs/report_plots_findings_design_review.md` and the code at HEAD `726dffd`.
Read-only. No source, test or other doc file was changed. No AWS call. No pytest, no ruff. One
read-only Python probe of the digit regex and of `join_uri` was run (output in N7 and N5).

Owner decisions respected by revision 2: free-form values stay `self_reported` with the note
"engine formula, script inputs" (section 4.4, decision 10); slice order 1, 3, 5, 6, 2, 4
(section 10).

## 1. Per-item table

Verdicts: **fixed**, **partly**, **not fixed**, **changed-ok** (handled another way, and that way
holds).

### Must-fix items

| Item | Verdict | Evidence |
|---|---|---|
| M1 number check, by value only | partly | 5.3 drops `verify_narration` for this page and fills `{key}` by code. Rounding, percent, sign, date, separator and locale cases close. Owner binding does not: see N1 |
| M1.1 no binding of a number to its owner | partly | `values[key].entity` binds the value to an entity in the packet, but `fill_sentence` prints only the number (5.3 rule 4). The owner word in the sentence is the model's. N1 |
| M1.2 sign never read | fixed | `signed_percent` is always printed with its sign by code (5.3 rule 4). Direction words next to it are not checked: N8 |
| M1.3 collisions grow with the packet | fixed | no value matching is left; `MAX_PACKET_KEYS = 300`, series never enter (5.3 rule 1) |
| M1.4 true sentences get marked (dates, `73,686`, `k`) | fixed | dates and counts are keys formatted by code (`kind` `date`, `count`) |
| M1.5 claims without a number pass | partly | 5.3 rule 6 adds a verdict-word check. It compares entity sets, not direction, and the word list is open: N2 |
| M1.6 ranking rule not in the flow | fixed | 5.3 rule 7 works on key labels, with a named test. `_RANKING` is where the design says (`backend/agent/narration.py:44-48`), the chat drop is at `:237-240` |
| M1.7 decimal commas | fixed | code formats; decision 5 keeps English first |
| M1 extra: cap the key list | fixed | 300 keys, 24,000 bytes (5.3 rules 1-2) |
| M1 extra: page says prose is model-written | fixed | 5.3 rule 8 |
| M1 extra: verdicts in the deterministic part | partly | 5.1 last paragraph says so, but rule 6 still lets a prose verdict through unmarked when the entity set matches: N2 |
| M2.1 control plane re-checks on read | fixed | 4.4 "The control plane is the boundary": `stat` before read, strict contract, caps. `ObjectStore.stat` and `ObjectMetadata.size_bytes` exist (`ml_engine/io/object_store.py:51`, `:29-31`). It covers tables only, not `result.json`: N4 |
| M2.2 only small numeric `metric_table` reaches the model | partly | 60 rows, numeric cells, key pattern, series never. But the design does not say how a cell is described to the model, and a `metric_table` cannot be told from raw rows by shape: N3 |
| M2.3 table name rule with a `../` test | fixed | `^[a-z0-9_]{1,40}$` in `layout.free_form_table`, six bad-name tests. The need is real: `ExperimentLayout.path` is a bare `join_uri` (`ml_engine/io/layout.py:122-123`). The same gap is open for `run_id`: N5 |
| M2.4 scrub, governance, size cap, names untrusted | fixed | 5.3 rule 2. `scrub_sensitive` is at `backend/agent/results.py:211`, `envelope` at `:89`. Note: `apply_governance` only touches `sample_values` and `top_values` (`backend/governance.py:61-85`), so on this packet it does nothing. The cut to 40 characters is what bounds a name |
| M2 caps (20 x 5,000 x 20, strings) | changed-ok | two kinds, no string cells, 10 tables, 256 KB |
| M3 backtest table label | fixed | every free-form value shown `self_reported` with the note; matches the owner rule. The packet of slice 5 does not say it uses the same relabel: N6 |
| M3 `report_engine_metric` callable by scripts | fixed | relabel in the report layer plus a test. `report_engine_metric` is public (`jobs/free_form/main.py:74-78`) |
| M3 `naive_baseline` has no label | fixed | shown `self_reported`, risk text names it |
| M4 owner check on report reads | fixed | section 8, in slice 1, REST and MCP, two tests. Code today matches the design's claim: `backend/api/routes/reports.py:55-62` and `mcp_server/server.py:825-827` have no check; the POST has one at `:33-34`. The test pattern cited exists (`tests/mcp/test_api_training.py:287`) |

### Should-fix items

| Item | Verdict | Evidence |
|---|---|---|
| S1-1 manifest entries | fixed | section 10 head and each slice. `plots.py` goes in `NEW` (`scripts/inherited_manifest.py:154`). `render.py`, `documents.py` and `contracts/report.py` are already in `NEW` and not hash-tracked (`scripts/inherited_manifest.py:172-177`), so slice 1 edits to them need no manifest change |
| S1-2 SVG out of the Report JSON | fixed | 3.4: figures passed beside the report to `render_html`. One choice is left open: N9 |
| S1-3 bar, error-bar, dot only | fixed | 3.2 table and slice 1 file list |
| S1-4 real test paths | fixed | all four files exist; `tests/reporting/` does not and is no longer named |
| S2 SVG writer rules | fixed | 3.3: element and attribute allowlist, no input in ids or attribute names, control characters removed, 60-character cap, fixed number format, parse test with hostile inputs |
| S3 WeasyPrint unproven | fixed | opt-in render test, image unchanged, decision 9. A WeasyPrint failure cannot break a report: `_render_pdf` catches it (`backend/services/reporting.py:130-134`) |
| S4 script text out of tool JSON | fixed | section 6: ref and hash only in the JSON |
| S5 image without registry host | fixed | section 6 |
| S6 review snapshot | fixed | 7.2: join on `(worker_id, claim_id)`, passed in by the agent tool, calling session only. Contract lines match (`ml_engine/contracts/agent.py:375-394`) |
| S7 EDA category values | fixed | 4.1 note and 5.3 rule 1 |
| S8 slice order | fixed | 1, 3, 5, 6, 2, 4 |
| S9 one kind-to-builder table, 4xx | changed-ok | lands in slice 3, the first slice that adds a kind in the new order |
| S10 cross-artifact checks only | partly | 7.1 drops the tautology. The script-hash row compares against `result.json`, which the script's own process can write: N10 |
| S11 services to agent import | fixed | 5.4: verifier in `ml_engine/reporting/prose.py`; one import of `scrub_sensitive`. `results.py` imports only stdlib, `backend.governance` and `ml_engine.contracts.agent` (`results.py:13-26`), so no cycle |
| S12 slice 4 inherited files | fixed | both files are hash-pinned (`tests/inherited_manifest.json:31`, `:37`); off switch for the free-form profiler call |
| S13 missing tests | fixed | every listed test is placed in a slice. The slice 5 "swapped" test cannot pass as worded: N1 |
| S14 rollback note | fixed | 3.4. The same note is missing for `result.json`: N11 |

### Nits, premises, decisions, samples

| Item | Verdict | Evidence |
|---|---|---|
| Nit: `narrative=` also not in MCP | fixed | sections 1 and 12 |
| Nit: bias formula | fixed | matches `sample_reports/prophet_recursive_README.md:7` |
| Nit: derived numbers in the engine | fixed | 5.2, `ml_engine/reporting/derived.py` |
| Nit: numbers in captions | fixed | captions hold only counts (3.4) |
| Nit: no content type on S3 objects | fixed | kept as is |
| Premises table | fixed | section 12; the lines I re-read all match |
| Platform rules table | partly | rows "model never sees rows" and "numbers come from the engine" still have the gaps in N3 and N1 |
| Decision 1 (who writes prose) | changed-ok | keys; `ReasoningClient.invoke(system_prompt, user_prompt)` fits one fixed-prompt call (`ml_engine/reasoning/client.py:15-18`) |
| Decisions 2, 3, 6, 7, 8 | fixed | kept |
| Decision 4 (noise band) | fixed | larger CV std of the two models; free-form has no verdict |
| Decision 5 (language) | fixed | English first |
| Decision 9 (WeasyPrint) | fixed | not yet |
| Decision 10 (label) | fixed | `self_reported` with the note, as the owner ruled |
| Sample: forecast headline | fixed | `set_headline`; its strings need a rule: N4 |
| Sample: numbers block, level check | fixed | 5.1 |
| Sample: asserted cutoffs | partly | `record_cutoff` is the script's own record. The page should say so: N12 |
| Sample: hindsight risk | partly | the trigger uses a `selection="nested"` attribute that the table contract in 4.4 does not have: N12 |
| Sample: "not checked", metric definitions, chart details, output files | fixed | 5.1, 3.2, 6. Output file names need a cap: N4 |

## 2. M1 in detail: what the key method closes

The method is not built yet, so this table is a reading of sections 5.3 and 5.4, not a probe.
The cases are the ones from the review's probe table.

| Case | With keys | Why |
|---|---|---|
| Wrong number ("12.0%") | closed | a digit left in the template is marked |
| Derived number not in the packet | closed | no key, so no way to write it without a digit |
| Rounded, coarse rounding, integer percent | closed | code formats from `decimals` |
| Fraction for a percent ("0.11") | closed | `kind` fixes the unit |
| Negative value, sign dropped | closed | `signed_percent` always prints the sign |
| Thousands separator, `k`, date | closed | `count` and `date` kinds are formatted by code |
| **Swapped owners** | **open** | `{e2} WAPE is {e1_wape_mean}` prints "ensemble WAPE is 11.0%". Both keys are known, no digit is left, both labels are `self_reported`, so rules 5, 6 and 7 all pass |
| **Wrong owner** | **open** | the model writes the name as a word: `XGB WAPE is {e1_wape_mean}`. Nothing checks a literal name |
| **Wrong metric** (new) | **open** | `RMSE is {e1_wape_mean}` prints the WAPE value under the word RMSE |
| No number ("Prophet is clearly better than XGB") | partly | rule 6 marks it only if no deterministic verdict has the same entity set. See N2 |
| Rank across labels | closed | rule 7, on keys |

The questions asked about new holes:

- **Wrong key for the right label**: open, as above (N1).
- **Key reuse**: a `count` or `date` key can sit under the wrong noun ("trained on `{n_folds}`
  years"). Open; N1's fix covers it.
- **Key injection**: entity names are script text and are put into the sentence by code. If the
  fill runs in two passes, a name such as `{n_folds}` is expanded in the second pass. A name can
  also carry its own digits ("wape 3.2 best"), which then stand in checked prose. N7.
- **Ranking words**: the list is open-ended and the check has no direction. N2.

## 3. New findings

### Must-fix (before slice 5)

**N1. A key binds the number, not the words around it.** `fill_sentence` replaces
`{e1_wape_mean}` with "11.0% (self_reported)" (5.3 rule 4). Whose number it is, and which metric,
is said by the model in the words next to it, or by a separate `{e2}` placeholder that code does
not pair with the value. So the swapped-owner and wrong-owner rows of the review's probe stay
open, and a wrong-metric row is added. The slice 5 test "swapped entity keys print the right
owner's number" cannot pass as worded: code has no way to know which owner the sentence meant.

Fix, in the design text: the fill prints the value **with its owner and metric**, written by
code. For example `{e1_wape_mean}` becomes "prophet mean WAPE 11.0% (self_reported)", and
`{n_folds}` becomes "5 folds". A wrong word next to it then reads as a visible contradiction
instead of a silent swap. Add one cheap check on top: a template that holds a packet entity name
or metric name as a literal word (outside a placeholder) is marked `[unverified]`. Reword the
test: "`{e2} is at {e1_wape_mean}` prints prophet's name next to prophet's number".

**N2. The verdict rule has no direction and no fixed scope.** Rule 6 keeps a verdict sentence
unmarked when "the deterministic part already states that verdict for the same entities", checked
on entity keys. "`{e3}` is better than `{e1}`" has the same entity set as the true verdict "e1 is
better than e3", so the reversed claim passes as checked. Negation ("is not better") passes the
same way. With literal names there are no entity keys at all, and the design does not say what an
empty set does. The word list (`_RANKING` plus seven additions) will never be complete: "smaller",
"larger", "above", "below", "exceeds", "leads", "reliable", "robust", "consistent", "significant"
are not in it.

Fix: use the key method for verdicts too. Each deterministic verdict gets a key (`v_best`,
`v_e3_vs_best`, `v_baseline`) and code writes the whole phrase ("prophet has the lowest mean
WAPE"). A verdict word in the template outside a placeholder marks the sentence, with no
exception. The word list then only catches leftovers, and the page note (rule 8) covers the rest.

**N3. A `metric_table` can still be raw rows, and the design does not say what the model is told
about a cell.** Two parts.

1. *Shape cannot prove aggregation.* A table of 60 rows with one key column and 12 numeric columns
   is a valid `metric_table`. So is 60 dataset rows with an id column and 12 numeric features. The
   key pattern `^[A-Za-z0-9_.=-]{1,40}$` accepts customer ids, phone numbers and account numbers.
   The control plane cannot recompute anything, because the data stays in SageMaker. With 10
   tables that is 7,200 cells on S3; the packet cap lets up to 300 of them reach the model per
   findings call. The inclusion order is fixed, so repeat calls send the same 300, not new ones.
2. *The description of a cell is not specified.* 4.4 says "numeric cells only" and 5.3 rule 1 says
   "string cells never do", but a number with no row key and no column name means nothing to the
   writer. `values[key].entity` points to an entity whose `name` is script text. So either the row
   keys reach the model as entity names (then "numeric cells only" is false and ids can leak), or
   they do not (then the cells are useless). A builder will pick the first.

So the answer to "can any raw row still reach the model through free-form tables" is: **yes, a
bounded amount**. `series` tables: no. String cells: no. `metric_table`: up to 300 numeric cells
per call, plus their row keys if those become entity names.

Fix, in the design text:

- Say how a cell is described: column name (already `^[a-z0-9_]{1,40}$`) and row key.
- Row keys reach the model only when they are ISO periods, or equal a name the control plane
  already holds (a model name in `comparison.json`, a metric name in `result.json`). Any other key
  is sent as a code-made id (`row_3`); the real key is shown only in the owner's HTML.
- Lower the model-bound amount: at most 120 `metric_table` cells and 30 row keys in a packet. A
  monthly backtest (24 rows x 3 metrics) and a variant-by-month table (5 x 12) both fit.
- State the residual in section 13: a script can pass a few raw numeric values as a "metric
  table". The control is the owner's approval of the script, which shows the code.
- State whether `metric_table` rows are in the stored report JSON. If they are, MCP `get_report`
  returns them whole (up to 600 rows), because only the agent tool drops `rows`
  (`backend/agent/results.py:61`, `:232-247`; `mcp_server/server.py:825-827`).

### Should-fix

**N4 (slice 3). The read-side re-check covers tables only.** `result.json` is written by the same
process as the script (`jobs/free_form/main.py:111-126`, script `exec` at `:224`), so it is as
untrusted as a table. The
design re-checks `tables/*` but reads `result.json` as is. Add to "The control plane is the
boundary": `stat` and a size cap for `result.json`; a cap on the number of metrics (for example
200) and on name length; rules for the new fields: headline `name` as an entity name, `unit`
matching a short pattern (for example `^[A-Za-z%/ ]{0,20}$`), `level` between 0 and 1, cutoff
`period` and dates as ISO strings, at most 120 cutoff rows. Output file names (section 6) are
script-chosen S3 keys: cap the count and the length, and show only names that pass a pattern.

**N5 (slice 3). `run_id` is not validated on the new report path.** "Free-form reports take a
`run_id` argument" (section 9). The agent tools restrict it
(`backend/agent/tools_free_form.py:60`, `^ff-[A-Za-z0-9_-]{1,64}$`). `ExperimentLayout.path` does
not: probe `join_uri("s3://b/exp/e1", "free_form", "../../other", "result.json")` returns
`s3://b/exp/e1/free_form/../../other/result.json`. Validate `run_id` with the same pattern inside
`ReportingService.build`, so REST and MCP get it too, with a `../` test. Also: reports are stored
at `reports/<kind>.json` (`ml_engine/io/layout.py:263-265`), so two free-form runs overwrite each
other and `get_report` has no way to ask for a run. Add a per-run path helper in `layout.py` and a
`run_id` argument on the read.

**N6 (slice 5). The packet must use the report's relabel.** 4.4 relabels in
`free_form_label`. 5.3 gives each packet value a `label` but does not say where it comes from. If
`build_packet` reads the stored label, a free-form SDK metric is `engine` in the packet, loses its
`(self_reported)` suffix and passes rule 7 against managed scores. One line: "`build_packet` takes
every free-form label from `free_form_label`", and one test.

**N7 (slice 5). Small holes in the fill and the digit check.**

- The digit check reuses `_NUMBER` (`ml_engine/reasoning/numbers.py:29`), whose lookbehind skips a
  digit after a word character or a dot. Probe: "F1 is .91", "model v2 wins", "x1.5 the baseline"
  and "WAPE11 percent" all give no token. Use a plain `\d` search for rule 5(a). It is simpler and
  stricter.
- Number words pass: "eleven percent", "twice the error", "half", "double". Add a short word list
  that marks the sentence.
- Say the fill is **one pass** (`re.sub` with a function), so text put in by code is never scanned
  again. Test: an entity named `{n_folds}` is printed as text.
- Entity names in prose: allow only `^[A-Za-z0-9_.=-]{1,40}$`; any other name is shown as "metric
  3". A script-chosen name with digits or words then cannot pose as a checked claim.
- The model's JSON: allow only known section names, cap sentences per section (for example 5) and
  sentence length (for example 300 characters). Say what an unknown key prints (for example
  `[?]`), not the raw `{bad_key}`.

**N8 (slice 5). Direction words beside a signed number.** "Over-forecast by `{e1_bias}`" prints
"over-forecast by -1.7%" when the value means under-forecast. For bias, let code write the
direction ("-1.7%, over-forecast") and add "over", "under", "rise", "fall", "drop", "increase",
"decrease" to the words that mark a sentence when written outside a placeholder.

**N9 (slice 1, nit-sized).** 3.4 offers two shapes: `build_*_report` returns a tuple, or a
separate `build_*_figures`. Pick the separate function. The tuple changes the return type that
`backend/services/reporting.py:65-68`, `:83-85` and the existing report tests use.

**N10 (slice 6). Script hash, right side.** 7.1 compares the script bytes with
`result.json.content_hash`. Compare with `ApprovedScript.content_hash` in `request.json`
(`ml_engine/contracts/free_form.py:77-81`), which the control plane wrote before the run, and use
`content_hash()` (`free_form.py:25-27`) rather than a second sha256. "Prose counts" is not a
cross-artifact check; move it out of that table.

**N11 (slice 3). Rollback and deploy order for `result.json`.** `FreeFormResult` is a
`StrictModel`. A new job image writing `tables`, headline and cutoffs breaks an older control
plane that reads `result.json` (the chat tools read it too). Say: deploy the control plane before
the job image, and name it next to the S14 note.

**N12 (slices 3 and 5). Two wording gaps.** (a) A passing cutoff row means the script's own
record is consistent, not that the split was checked. Call the rows "declared by the script
(self_reported)" and add "cutoffs are the script's own record" to the fixed "Not checked" list.
(b) The hindsight risk depends on `selection="nested"`, which the table contract in 4.4 does not
define. Add the field to `write_metric_table` and the contract, with its allowed values.

**N13 (owner note, not a design defect).** Section 13 tells the owner that the chat path prints
`engine` for free-form SDK metrics (`results.py:390`). Two more places do the same and should be
in that note: `backend/services/free_form.py:393` marks such a metric `comparable` with managed
scores, and the tool text says "only engine metrics compare with managed models"
(`backend/agent/tools_free_form.py:289-290`). After slice 3 the report will say `self_reported`
and the chat will say `engine` for the same number.

**N14 (slices 3 and 5). Size.** Slice 3 holds four SDK calls, three metrics, a contract, a layout
helper, the job write, the read-side re-check, the dispatch table on three surfaces, the report
builder and four new chart kinds, at "550 + 450" lines. Split it: 3a (tables, contract, name
check, read-side re-check, dispatch, report with tables and metric bars) and 3b (line, band,
heatmap, period bars, headline, cutoffs). 3a is the safety boundary and deserves its own review.

### Nits

- 3.3: `html.escape` leaves `\ufffe`, `\uffff` and lone surrogates, which are not valid XML and
  fail the planned `ElementTree` parse test. Strip them with the control characters.
- 4.4 step 2: after `stat`, also check `len(bytes)` after the read; the object can change in
  between.
- 5.2: compute gaps from unrounded values and say so, or "11.0 vs 11.4, gap 0.3" will appear.
- 5.3 rule 7 leaves a sentence out when labels differ. Say which label `count` and `date` keys
  carry, and exempt them, or "with `{n_folds}` folds, WAPE was `{e2_wape_mean}`" is dropped.
- 5.1 level check: require at least 7 rows per mean, so a mean of one row is not a raw value.
- Section 6: an image URI in tag form has no digest; say "name and tag, or digest when present".

## 4. Final verdict

| Slice | Ready? | What is needed first |
|---|---|---|
| 1 (plots, owner checks) | **yes** | nothing blocking. Take N9 while building |
| 3 (free-form report, SDK tables) | **yes, after text edits** | N4, N5, N11 and N12(b). Answer N3's last bullet here (are `metric_table` rows in the stored report JSON). Decide the split in N14 |
| 5 (findings page) | **no** | N1, N2 and N3 change what `fill_sentence` and `build_packet` do. Then N6, N7, N8 |
| 6, 2, 4 | not re-reviewed in depth | N10 for slice 6 |

Revision 2 fixed M3 and M4 fully, and M2 for series, string cells, names and size. What is left
of M1 and M2 is narrower than before: the number itself can no longer be wrong, but its owner
words can, and a small numeric table can still be raw values.

## 5. What I checked

- Read in full: `AGENTS.md`, the review, revision 2 of the design, `backend/agent/results.py`,
  `backend/governance.py`, `jobs/free_form/main.py`, `backend/api/routes/reports.py`,
  `ml_engine/reporting/render.py`, `backend/agent/tools_reports.py`,
  `backend/agent/narration.py:1-260`.
- Read at the cited lines: `ml_engine/reasoning/numbers.py:20-40`, `ml_engine/io/layout.py`
  (`:75`, `:122-123`, `:263-265`, `:380-437`, `:619-639`), `ml_engine/io/object_store.py:24-60`,
  `ml_engine/sdk/results.py`, `ml_engine/sdk/metrics.py:1-30`,
  `ml_engine/contracts/free_form.py:25-27`, `:77-92`, `:158-200`, `mcp_server/server.py:792-832`,
  `scripts/inherited_manifest.py:18-30`, `:148-177`, `tests/test_inherited_manifest.py`,
  `tests/inherited_manifest.json` (reporting, SDK, free-form, layout, eda, profiling entries),
  `ml_engine/contracts/agent.py:372-398`, `backend/services/reporting.py:1-134`,
  `ml_engine/contracts/report.py`, `ml_engine/contracts/common.py:1-14`,
  `backend/services/reasoning.py:1-80`, `ml_engine/reasoning/client.py` (method names),
  `backend/services/free_form.py:360-398`, `backend/agent/tools_free_form.py` (id patterns, tool
  text), `tests/mcp/test_api_training.py:280-300`, `Dockerfile:34-37`, `pyproject.toml:33-35`,
  `sample_reports/prophet_recursive_README.md:5-9`.
- That the four named test files exist.
- One read-only probe: `_NUMBER` on ten strings, and `join_uri` with a `../` segment.

## 6. What I did not check

- No pytest, no ruff, no WeasyPrint run. The key method does not exist yet, so section 2 is a
  reading of the design, not a test.
- Slices 6, 2 and 4 were read only for the review items they answer. `jobs/training`,
  `jobs/validation` and the profiler were not opened.
- Whether any agent tool can read `free_form/<run>/tables/*.json` by artifact ref.
- The job role's IAM policy, so whether a script can also overwrite `request.json` (N10).
- Whether REST and MCP findings builds have any spend limit on the Bedrock call (decision 2
  covers the agent path only).
- How `require_owner` behaves under the dev identity.
- `ml_engine/evaluation/evaluator.py`, `backend/services/experiments.py:837`,
  `ml_engine/contracts/eda.py`: taken from the first review, not re-read.
