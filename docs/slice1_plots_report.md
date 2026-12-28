# Slice 1 report: SVG plots in EDA and comparison reports, owner checks on report reads

Built from `docs/report_plots_findings_design.md` (section 10 "Slice 1", sections 3.1-3.5, 4.1,
4.2, 8) and `docs/report_plots_findings_design_recheck.md` (nit N9). Offline only, no AWS, no new
dependency, nothing committed or pushed. Files keep CRLF endings like the rest of the repo.

## N9 choice

Separate functions, not a tuple. `build_eda_report` and `build_comparison_report` keep their
return type (`Report`). New `build_eda_figures(eda=...)` and `build_comparison_figures(summary=...)`
return `list[ReportFigure]`. The service calls both and passes the figures to
`render_html(report, figures)`. `attach_figure_titles(report, figures)` sets
`ReportSection.figure_titles` on a copy of the report. Images are never in the stored JSON.

## Files changed

| File | Change |
|---|---|
| `ml_engine/reporting/plots.py` | NEW. `bar_chart`, `error_bar_chart`, `dot_chart`, `make_figure`, `cap_figures`, `ReportFigure`, `Chart`. Allowlist writer: every element and attribute is checked, a bad one raises `ValueError`. Labels are cleaned (XML-invalid characters, surrogates, `\ufffe`, `\uffff` removed), cut to 60 characters and escaped. Fixed palette, fixed number format, NaN/inf/None skipped and counted. Caps: 40 bars, 30 figures, 200 KB per SVG |
| `ml_engine/reporting/documents.py` | `build_eda_figures` (missing %, target classes or quantile strip, associations, numeric spread), `build_comparison_figures` (score per model with CV mean and std, per-fold dots, importance), `attach_figure_titles` |
| `ml_engine/reporting/render.py` | `render_html(report, figures=())`. Each figure goes after the heading of its section, with a `<figcaption>`. With no figures the output is byte-identical |
| `ml_engine/contracts/report.py` | `ReportSection.figure_titles: list[str] = []` (additive; old JSON loads) |
| `backend/services/reporting.py` | builds figures, sets titles, passes figures to `render_html` |
| `backend/api/routes/reports.py` | REST GET now calls `principal` and `require_owner` |
| `mcp_server/server.py` | `get_report` gains `user: str | None = None` and `require_owner` |
| `scripts/inherited_manifest.py`, `tests/inherited_manifest.json` | `plots.py` in `NEW`; manifest regenerated (one added line) |
| `tests/fixtures/pre_agent_surface.json` | one line: `get_report` args now `["experiment_id", "kind?", "user?"]`. This file is outside the slice-1 list, but `test_pre_agent_surface_matches_baseline` fails without it. The change is the additive `user` argument the design asks for |

## Tests added (written first; seen failing)

| File | Tests | Seen failing first |
|---|---|---|
| `tests/ml_engine/test_reporting.py` | 10 plot tests + 1 opt-in WeasyPrint render | ImportError (`plots` missing) |
| `tests/ml_engine/test_reporting_documents.py` | 9: figure values equal artifact values, empty charts skipped, regression quantile strip, CV and single-split score figures, HTML unchanged without figures, hostile label escaped in HTML, no SVG in report JSON, old JSON without `figure_titles` loads | module import failed (new names) |
| `tests/mcp/test_mcp_reporting.py` | MCP `get_report` owner check (denied -> NOT_AUTHORIZED), owner still reads, no `<svg` in `get_report` output | owner-check test failed |
| `tests/mcp/test_api_training.py` | REST GET: owner reads (200), foreign user 403, no SVG in the body | 200 != 403 |

Plot tests cover: same input gives same bytes, no `\r`; SVG parses with `ElementTree` and every
element and attribute is in the allowlist, for hostile labels (`<script>`, quotes, `&`, `]]>`,
control characters, lone surrogate, a 10,000-character label); NaN/inf/None skipped and counted;
empty input; "N more not shown"; the 200 KB and 30-figure caps become notes.

## Results (`.venv\Scripts\python`, one process at a time)

| Command | Result |
|---|---|
| `pytest tests/ml_engine/test_reporting.py tests/ml_engine/test_reporting_documents.py tests/test_inherited_manifest.py` | all pass, 1 skipped (WeasyPrint not installed) |
| `pytest tests/mcp/test_mcp_reporting.py` | 5 passed |
| `pytest tests/mcp/test_api_training.py` | 13 passed |
| `pytest tests/mcp/test_mcp_server.py tests/agent/test_tools_reports_free_form.py` | 27 passed (run to check the surface fixture) |
| `ruff check .` | All checks passed |

## Not done or not checked

- WeasyPrint PDF: the render test is skipped here (package absent). Whether inline SVG text renders
  in the PDF is unproven; HTML is the reference. The server image is unchanged.
- Not looked at in a browser. The SVG layout (label widths, 900 px wide, value text at the right) was
  only checked by parsing, not by eye.
- Owner check uses `monkeypatch` on `authorizer.require_owner` (the repo's existing pattern). Under
  the dev identity every call is `dev@local`, so a real two-user run was not tested.
- Slice 2 figures (leakage bars, category bars, train vs validation, threshold curve) and slices 3-6
  are not built. `build_eda_figures` takes no `leakage` argument yet.
- The agent `get_report` tool (`backend/agent/tools_reports.py`) was not changed; it reads the same
  stored JSON, which has no SVG.
- Not run: the full suite (host memory). Only the files above.
- Risk: reports stored before this change have no `figure_titles`; they load. After a code rollback
  the new field makes new report JSON unreadable by old code (regenerate or delete `reports/*.json`).
