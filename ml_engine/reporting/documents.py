"""Assemble report documents from existing artifacts (requirement 14). Pure; computes nothing.

Every value in a ``Report`` is copied from the EDA report, the comparison or the summary. These
builders never recompute a statistic, so a report cannot drift from the artifacts it summarises.
The model-comparison report includes everything brief §9 asks for that the artifacts carry:
algorithms, feature sets, metrics, importance, ranking, duration, failures and warnings. Spot/cost
is deliberately absent — that is the MLOps team's domain (owner decision), not ML Factory's report.
"""

from datetime import UTC, datetime

from ml_engine.contracts.common import ModelRunStatus
from ml_engine.contracts.comparison import ComparisonReport, ExperimentSummary
from ml_engine.contracts.eda import EdaReport
from ml_engine.contracts.leakage import LeakageReport
from ml_engine.contracts.report import Report, ReportKind, ReportSection
from ml_engine.io.layout import COMPARISON_FILE, EDA_FILE, LEAKAGE_FILE, SUMMARY_FILE
from ml_engine.reporting.plots import (
    ReportFigure,
    bar_chart,
    cap_figures,
    dot_chart,
    error_bar_chart,
    make_figure,
)


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_eda_report(
    *,
    eda: EdaReport,
    leakage: LeakageReport | None = None,
    narrative: str | None = None,
    narrative_source: str | None = None,
) -> Report:
    sections: list[ReportSection] = []

    sections.append(
        ReportSection(
            title="Dataset",
            rows=[
                {"metric": "Rows", "value": _fmt(eda.dataset.row_count)},
                {"metric": "Columns", "value": _fmt(eda.dataset.column_count)},
                {
                    "metric": "Duplicate rows",
                    "value": f"{eda.dataset.duplicate_row_percentage:.2f}%",
                },
                {"metric": "Sampled", "value": _fmt(eda.dataset.sampled)},
                {"metric": "Format", "value": eda.dataset.file_format},
            ],
        )
    )

    target = eda.target
    sections.append(
        ReportSection(
            title="Target",
            rows=[
                {"metric": "Column", "value": target.column},
                {
                    "metric": "Problem type",
                    "value": _fmt(
                        target.inferred_problem_type.value if target.inferred_problem_type else None
                    ),
                },
                {"metric": "Missing", "value": f"{target.missing_percentage:.2f}%"},
                {"metric": "Imbalance ratio", "value": _fmt(target.imbalance_ratio)},
            ],
        )
    )

    sections.append(
        ReportSection(
            title="Columns",
            summary=f"{len(eda.columns)} columns profiled.",
            rows=[
                {
                    "name": c.name,
                    "type": c.semantic_type.value,
                    "missing": f"{c.missing_percentage:.1f}%",
                    "unique": _fmt(c.unique_count),
                }
                for c in eda.columns
            ],
        )
    )

    if eda.target_associations:
        sections.append(
            ReportSection(
                title="Strongest target associations",
                summary="A lone predictor near 1.0 is the loudest sign of a leak (not proof).",
                rows=[
                    {"feature": a.feature, "method": a.method, "score": _fmt(a.score)}
                    for a in eda.target_associations[:20]
                ],
            )
        )

    if leakage and leakage.findings:
        sections.append(
            ReportSection(
                title="Deterministic leakage findings",
                rows=[
                    {
                        "feature": f.feature,
                        "rule": f.rule,
                        "risk": f.risk_level.value,
                        "severity": f.severity.value,
                    }
                    for f in leakage.findings
                ],
            )
        )

    if eda.warnings:
        sections.append(
            ReportSection(
                title="Warnings",
                notes=[f"[{w.severity.value}] {w.message}" for w in eda.warnings],
            )
        )

    sources = [EDA_FILE]
    if leakage and leakage.findings:
        sources.append(LEAKAGE_FILE)
    return Report(
        experiment_id=eda.experiment_id,
        kind=ReportKind.EDA,
        title=f"EDA report — {eda.experiment_id}",
        generated_at=datetime.now(UTC),
        sections=sections,
        source_artifacts=sources,
        narrative=narrative,
        narrative_source=narrative_source,
    )


def _cv_sections(comparison: ComparisonReport) -> list[ReportSection]:
    """The cross-validation and Test_Fold sections (Req 11.2, 11.3).

    Empty in Single_Split_Mode, so single-split reports are unchanged. Every number is copied
    from the comparison's CV summaries and the Test_Evaluation report.
    """
    sections: list[ReportSection] = []
    info = comparison.cross_validation
    if info is not None:
        # Scheme / K / Test_Fold size.
        overview_rows = [
            {"metric": "CV scheme", "value": info.scheme.value},
            {"metric": "Folds (K)", "value": _fmt(info.folds)},
        ]
        if info.test_row_count is not None:
            overview_rows.append({"metric": "Test_Fold rows", "value": _fmt(info.test_row_count)})
        sections.append(
            ReportSection(
                title="Cross-validation",
                summary=(
                    "CV estimate (mean of K folds); the Refit_Model itself is not measured. "
                    "Ranking is by mean CV score."
                ),
                rows=overview_rows,
            )
        )
        # Per-Run mean ± std and min/max per metric, plus per-fold primary values and the flag.
        per_run_rows: list[dict[str, str]] = []
        for entry in comparison.models:
            cv = entry.cv
            if cv is None:
                continue
            fold_values = ", ".join(_fmt(v) for v in cv.primary_fold_values)
            for metric_name, agg in cv.metrics.items():
                per_run_rows.append(
                    {
                        "model": entry.display_name,
                        "metric": metric_name,
                        "mean ± std": f"{_fmt(agg.mean)} ± {_fmt(agg.std)}",
                        "min": _fmt(agg.min),
                        "max": _fmt(agg.max),
                        "folds": _fmt(agg.fold_count),
                    }
                )
            per_run_rows.append(
                {
                    "model": entry.display_name,
                    "metric": f"{comparison.primary_metric} (per fold)",
                    "mean ± std": fold_values or "—",
                    "min": "",
                    "max": "",
                    "folds": "unstable" if cv.instability_flag else "stable",
                }
            )
        if per_run_rows:
            sections.append(
                ReportSection(
                    title="Cross-validation — per-model fold metrics",
                    summary=(
                        "Mean ± standard deviation and min/max of every metric across folds, "
                        "with the per-fold primary-metric values and the instability flag."
                    ),
                    rows=per_run_rows,
                )
            )
    # The Test_Evaluation is reported in its own section and never affects the ranking (Req 11.2).
    test = comparison.test_evaluation
    if test is not None:
        test_rows: list[dict[str, str]] = []
        for run in test.runs:
            base = {"model": run.model_name, "status": run.status}
            if run.status == "completed" and run.metrics:
                for metric_name, value in run.metrics.items():
                    test_rows.append({**base, "metric": metric_name, "value": _fmt(value)})
            else:
                test_rows.append(
                    {**base, "metric": "—", "value": run.message or run.error_code or "—"}
                )
        sections.append(
            ReportSection(
                title="Test evaluation",
                summary=(
                    f"{test.test_row_count} untouched test rows scored once with the "
                    f"{test.model_source.replace('_', ' ')}; "
                    "never used for ranking, tuning or thresholds."
                ),
                rows=test_rows,
            )
        )
    return sections


def build_comparison_report(
    *,
    summary: ExperimentSummary,
    narrative: str | None = None,
    narrative_source: str | None = None,
) -> Report:
    comparison: ComparisonReport | None = summary.comparison
    sections: list[ReportSection] = []
    config = summary.config

    sections.append(
        ReportSection(
            title="Experiment",
            rows=[
                {"metric": "Name", "value": summary.name},
                {"metric": "Status", "value": summary.status.value},
                {"metric": "Target", "value": config.target_column},
                {"metric": "Problem type", "value": config.problem_type.value},
                {"metric": "Primary metric", "value": config.primary_metric},
                {"metric": "Validation fraction", "value": _fmt(config.split.validation_fraction)},
                {"metric": "Random seed", "value": _fmt(config.split.random_seed)},
                {"metric": "Selected features", "value": _fmt(summary.selected_feature_count)},
                {"metric": "Excluded features", "value": _fmt(summary.excluded_feature_count)},
            ],
        )
    )

    if comparison:
        cv_mode = comparison.cross_validation is not None
        headline = (
            f"Best: {comparison.best_model} "
            f"({comparison.primary_metric}={_fmt(comparison.best_score)}). "
            f"{comparison.succeeded_count} succeeded, {comparison.failed_count} failed."
        )
        if cv_mode:
            # The headline is the cross-validated estimate, not a measurement of any single
            # fitted model (Req 11.3).
            headline += (
                " Scores are the CV estimate (mean of K folds); "
                "the Refit_Model itself is not measured."
            )
        sections.append(
            ReportSection(
                title="Model comparison",
                summary=headline,
                rows=[
                    {
                        "rank": _fmt(e.rank),
                        "model": e.display_name,
                        "status": e.status.value,
                        comparison.primary_metric: _fmt(e.primary_score),
                        "features": _fmt(e.feature_count),
                        "seconds": _fmt(e.training_duration_seconds),
                        "note": e.failure_message or "",
                    }
                    for e in comparison.models
                ],
            )
        )
        sections.extend(_cv_sections(comparison))

    if summary.best_model_importance and summary.best_model_importance.entries:
        sections.append(
            ReportSection(
                title="Best model — feature importance",
                summary=f"Method: {summary.best_model_importance.method}.",
                rows=[
                    {"rank": _fmt(e.rank), "feature": e.feature, "importance": _fmt(e.importance)}
                    for e in summary.best_model_importance.entries[:25]
                ],
            )
        )

    sections.append(
        ReportSection(
            title="Feature selection",
            rows=[
                {"role": "selected", "feature": f}
                for f in config.feature_selection.selected_features
            ]
            + [
                {"role": "excluded", "feature": f}
                for f in config.feature_selection.excluded_features
            ],
        )
    )

    if summary.warnings:
        sections.append(
            ReportSection(
                title="Warnings",
                notes=[f"[{w.severity.value}] {w.message}" for w in summary.warnings],
            )
        )

    return Report(
        experiment_id=summary.experiment_id,
        kind=ReportKind.MODEL_COMPARISON,
        title=f"Model comparison — {summary.name}",
        generated_at=datetime.now(UTC),
        sections=sections,
        source_artifacts=[SUMMARY_FILE, COMPARISON_FILE],
        narrative=narrative,
        narrative_source=narrative_source,
    )


# --- figures (slice 1): drawn from the same artifacts, passed beside the Report ------------------
def attach_figure_titles(report: Report, figures: list[ReportFigure]) -> Report:
    """Return the report with each section's ``figure_titles`` set. Images stay out of it."""
    sections = [
        section.model_copy(
            update={"figure_titles": [f.title for f in figures if f.section_title == section.title]}
        )
        for section in report.sections
    ]
    return report.model_copy(update={"sections": sections})


def build_eda_figures(*, eda: EdaReport) -> list[ReportFigure]:
    figures: list[ReportFigure] = []

    def add(section: str, title: str, kind: str, chart) -> None:
        figures.append(make_figure(section, title, kind, chart, EDA_FILE))

    missing = sorted(
        ((c.name, c.missing_percentage) for c in eda.columns if c.missing_percentage > 0),
        key=lambda item: -item[1],
    )
    if missing:
        title = "Missing values per column (%)"
        add("Columns", title, "bar", bar_chart(title, missing, max_bars=30))

    target = eda.target
    if target.class_distribution:
        title = "Target classes (rows)"
        counts = [(e.label, e.count) for e in target.class_distribution]
        add("Target", title, "bar", bar_chart(title, counts))
    elif target.numeric is not None:
        title = "Target quantiles (q01 to q99)"
        add("Target", title, "dot", dot_chart(title, [(target.column, _quantiles(target.numeric))]))

    if eda.target_associations:
        title = "Strongest target associations"
        top = [(a.feature, a.score) for a in eda.target_associations[:20]]
        add("Strongest target associations", title, "bar", bar_chart(title, top))

    spread = sorted(
        (c for c in eda.columns if c.numeric is not None and c.numeric.std is not None),
        key=lambda c: -(c.numeric.std**2),
    )[:20]
    if spread:
        title = "Numeric spread (q01 to q99)"
        rows = [(c.name, _quantiles(c.numeric)) for c in spread]
        add("Columns", title, "dot", dot_chart(title, rows, per_row_scale=True))
    return cap_figures(figures)


def _quantiles(stats) -> list[float | None]:
    return [stats.q01, stats.q05, stats.q25, stats.median, stats.q75, stats.q95, stats.q99]


def build_comparison_figures(*, summary: ExperimentSummary) -> list[ReportFigure]:
    figures: list[ReportFigure] = []
    comparison = summary.comparison
    if comparison is not None:
        primary = comparison.primary_metric
        done = [e for e in comparison.models if e.status is ModelRunStatus.COMPLETED]
        cv_items = [
            (e.display_name, e.cv.metrics[primary].mean, e.cv.metrics[primary].std)
            for e in done
            if e.cv is not None and primary in e.cv.metrics
        ]
        if cv_items:
            title = "Primary score per model (CV mean, std bar)"
            chart = error_bar_chart(title, cv_items)
            figures.append(
                make_figure("Model comparison", title, "error_bar", chart, COMPARISON_FILE)
            )
        else:
            plain = [(e.display_name, e.primary_score) for e in done if e.primary_score is not None]
            if plain:
                title = "Primary score per model"
                figures.append(
                    make_figure(
                        "Model comparison", title, "bar", bar_chart(title, plain), COMPARISON_FILE
                    )
                )
        folds = [
            (
                f"{e.display_name} (unstable)" if e.cv.instability_flag else e.display_name,
                e.cv.primary_fold_values,
            )
            for e in done
            if e.cv is not None and e.cv.primary_fold_values
        ]
        if folds:
            title = "Primary score per fold"
            figures.append(
                make_figure(
                    "Cross-validation — per-model fold metrics",
                    title,
                    "dot",
                    dot_chart(title, folds),
                    COMPARISON_FILE,
                )
            )
    importance = summary.best_model_importance
    if importance is not None and importance.entries:
        title = "Feature importance, best model"
        items = [(e.feature, e.importance) for e in importance.entries[:25]]
        figures.append(
            make_figure(
                "Best model — feature importance",
                title,
                "bar",
                bar_chart(title, items),
                SUMMARY_FILE,
            )
        )
    return cap_figures(figures)
