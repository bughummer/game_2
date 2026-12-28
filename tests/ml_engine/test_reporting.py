"""Comparison must rank in the right direction and represent failures honestly."""

from datetime import UTC, datetime

import pytest

from ml_engine.contracts.common import ExperimentStatus, ModelRunStatus, ProblemType
from ml_engine.contracts.metrics import MetricSet
from ml_engine.contracts.model import ModelFailure, ModelMetadata
from ml_engine.reporting import build_comparison, final_status


def _metadata(name: str, **metrics) -> ModelMetadata:
    return ModelMetadata(
        experiment_id="exp-1",
        model_name=name,
        display_name=name.title(),
        status=ModelRunStatus.COMPLETED,
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        library="test",
        library_version="1.0",
        metrics=MetricSet(values=metrics),
        training_duration_seconds=1.0,
        feature_count=5,
    )


def _failure(name: str) -> ModelFailure:
    return ModelFailure(
        experiment_id="exp-1",
        model_name=name,
        error_code="MODEL_TRAINING_FAILED",
        message="the library ran out of memory",
        failed_at=datetime.now(UTC),
    )


def test_maximized_metric_ranks_highest_first():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=0.7), _metadata("b", roc_auc=0.9)],
        failures=[],
    )
    assert comparison.best_model == "b"
    assert [entry.model_name for entry in comparison.models] == ["b", "a"]


def test_minimized_metric_ranks_lowest_first():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.REGRESSION,
        primary_metric="rmse",
        successes=[
            _metadata("a", rmse=10.0).model_copy(update={"problem_type": ProblemType.REGRESSION}),
            _metadata("b", rmse=4.0).model_copy(update={"problem_type": ProblemType.REGRESSION}),
        ],
        failures=[],
    )
    assert comparison.best_model == "b"
    assert comparison.direction.value == "minimize"


def test_failed_models_appear_without_a_rank():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=0.8)],
        failures=[_failure("b")],
    )
    failed = next(entry for entry in comparison.models if entry.model_name == "b")
    assert failed.status is ModelRunStatus.FAILED
    assert failed.rank is None
    assert failed.failure_message
    assert comparison.succeeded_count == 1 and comparison.failed_count == 1


def test_partial_failure_completes_with_warnings():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=0.8)],
        failures=[_failure("b")],
    )
    assert final_status(comparison) is ExperimentStatus.COMPLETED_WITH_WARNINGS


def test_total_failure_fails_the_experiment():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[],
        failures=[_failure("a")],
    )
    assert final_status(comparison) is ExperimentStatus.FAILED
    assert comparison.best_model is None


def test_clean_run_completes():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=0.8), _metadata("b", roc_auc=0.7)],
        failures=[],
    )
    assert final_status(comparison) is ExperimentStatus.COMPLETED


def test_model_without_the_primary_metric_cannot_be_best():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", accuracy=0.99)],
        failures=[],
    )
    assert comparison.best_model is None
    assert any(w.rule == "no_rankable_model" for w in comparison.warnings)


def test_tied_models_are_called_out():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=0.8), _metadata("b", roc_auc=0.8)],
        failures=[],
    )
    assert any(w.rule == "models_statistically_indistinguishable" for w in comparison.warnings)


def test_best_score_matches_the_best_model():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=0.71), _metadata("b", roc_auc=0.93)],
        failures=[],
    )
    assert comparison.best_score == pytest.approx(0.93)


def test_a_perfect_score_is_flagged_as_probable_leakage():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=1.0)],
        failures=[],
    )
    warning = next(w for w in comparison.warnings if w.rule == "suspiciously_perfect_score")
    assert warning.category.value == "leakage"


def test_a_normal_score_is_not_flagged():
    comparison = build_comparison(
        experiment_id="exp-1",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        successes=[_metadata("a", roc_auc=0.87)],
        failures=[],
    )
    assert not any(w.rule == "suspiciously_perfect_score" for w in comparison.warnings)


# --- SVG plots (report plots, slice 1) --------------------------------------------------------

import math  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

from ml_engine.reporting import plots  # noqa: E402

_HOSTILE = [
    "<script>alert(1)</script>",
    'a"b',
    "a'b",
    "a&b",
    "x]]>y",
    "ctl\x00\x01\x08\x0b\x1fchars",
    "\ufffe\uffff\ud800end",
    "L" * 10_000,
]


def _check_allowlist(svg: str) -> ET.Element:
    root = ET.fromstring(svg)  # must be well-formed XML
    for element in root.iter():
        tag = element.tag.split("}")[-1]
        assert tag in plots.ALLOWED_ELEMENTS, tag
        for name in element.attrib:
            assert name in plots.ALLOWED_ATTRIBUTES, name
    return root


def _all_charts() -> list[plots.Chart]:
    rows = [(label, 0.5) for label in _HOSTILE]
    return [
        plots.bar_chart("t", rows),
        plots.error_bar_chart("t", [(label, 0.5, 0.1) for label in _HOSTILE]),
        plots.dot_chart("t", [(label, [0.1, 0.2, 0.9]) for label in _HOSTILE]),
        plots.dot_chart("t", [(label, [1.0, 5.0]) for label in _HOSTILE], per_row_scale=True),
    ]


def test_plots_are_deterministic_and_use_unix_newlines():
    first = plots.bar_chart("Missing", [("a", 1.0), ("b", 2.5)])
    second = plots.bar_chart("Missing", [("a", 1.0), ("b", 2.5)])
    assert first.svg == second.svg
    assert "\r" not in first.svg


def test_plots_parse_and_stay_inside_the_allowlist_with_hostile_labels():
    for chart in _all_charts():
        root = _check_allowlist(chart.svg)
        assert root.attrib["viewBox"] and root.attrib["width"] and root.attrib["height"]
        assert "<script" not in chart.svg
        assert "\x00" not in chart.svg and "\ufffe" not in chart.svg
        assert "L" * 61 not in chart.svg  # labels are cut to MAX_LABEL_CHARS


def test_non_finite_and_missing_values_are_skipped_and_counted():
    chart = plots.bar_chart("t", [("a", 1.0), ("b", math.nan), ("c", math.inf), ("d", None)])
    _check_allowlist(chart.svg)
    assert chart.not_drawn == 3
    dots = plots.dot_chart("t", [("a", [1.0, math.nan, None, 2.0])])
    assert dots.not_drawn == 2


def test_empty_input_gives_a_valid_svg():
    for chart in (
        plots.bar_chart("t", []),
        plots.error_bar_chart("t", []),
        plots.dot_chart("t", []),
    ):
        _check_allowlist(chart.svg)


def test_bar_chart_shows_at_most_max_bars_and_counts_the_rest():
    chart = plots.bar_chart("t", [(f"f{i}", float(i)) for i in range(plots.MAX_BARS + 7)])
    assert chart.not_shown == 7
    root = _check_allowlist(chart.svg)
    assert len([e for e in root.iter() if e.tag.endswith("rect")]) <= plots.MAX_BARS + 1


def test_bar_values_are_written_as_given():
    chart = plots.bar_chart("t", [("charges", 0.95)])
    assert "0.9500" in chart.svg and "charges" in chart.svg


def test_a_figure_over_the_size_cap_is_replaced_by_a_note():
    big = plots.Chart(svg="<svg>" + "x" * plots.MAX_SVG_BYTES + "</svg>", not_drawn=0, not_shown=0)
    figure = plots.make_figure("S", "T", "bar", big, "eda/eda.json")
    assert figure.svg == "" and "not shown" in figure.caption


def test_figures_over_the_count_cap_become_notes():
    chart = plots.bar_chart("t", [("a", 1.0)])
    figures = [plots.make_figure("S", f"T{i}", "bar", chart, "x.json") for i in range(33)]
    capped = plots.cap_figures(figures)
    assert len(capped) == 33
    assert all(f.svg for f in capped[: plots.MAX_FIGURES])
    assert all(f.svg == "" and "not shown" in f.caption for f in capped[plots.MAX_FIGURES :])


def test_figure_caption_counts_skipped_points():
    chart = plots.bar_chart("t", [("a", 1.0), ("b", math.nan)])
    figure = plots.make_figure("S", "T", "bar", chart, "x.json")
    assert "1 point not drawn" in figure.caption


def test_weasyprint_renders_a_figure_when_installed():
    weasyprint = pytest.importorskip("weasyprint")
    svg = plots.bar_chart("t", [("a", 1.0), ("b", 2.0)]).svg
    pdf = weasyprint.HTML(string=f"<html><body>{svg}</body></html>").write_pdf()
    assert pdf.startswith(b"%PDF")
