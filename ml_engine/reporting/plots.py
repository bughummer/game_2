"""Small SVG charts for reports: bar, error-bar and dot. Pure, deterministic, no dependency.

Safety rules (design section 3.3):

* The SVG is built only from an allowlist of elements and attributes (``ALLOWED_ELEMENTS``,
  ``ALLOWED_ATTRIBUTES``). A tag or attribute outside it raises ``ValueError`` at build time.
* No input string goes into an element name, id, class, attribute name, colour or CSS value.
  Colours come from a fixed palette.
* Input strings appear only as text nodes and in ``aria-label``/``<title>``, after XML-invalid
  characters are removed, the string is cut to ``MAX_LABEL_CHARS`` and it is HTML-escaped.
* Numbers are written with one fixed format, from finite values only. NaN, inf and ``None`` are
  skipped and counted, so the caption can say how many points were not drawn.

Figures are returned beside the ``Report``, never inside it (design section 3.4).
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from html import escape

# shortcut: bar, error-bar and dot charts only; lines, bands and heatmaps arrive with slice 3.
ALLOWED_ELEMENTS = frozenset({"svg", "g", "rect", "line", "polyline", "circle", "text", "title"})
ALLOWED_ATTRIBUTES = frozenset(
    {
        "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "width", "height", "viewBox",
        "points", "fill", "stroke", "stroke-width", "stroke-dasharray", "opacity", "font-size",
        "text-anchor", "transform", "xmlns", "role", "aria-label",
    }
)  # fmt: skip

MAX_LABEL_CHARS = 60
MAX_BARS = 40
MAX_FIGURES = 30
MAX_SVG_BYTES = 200_000

_VISIBLE_LABEL_CHARS = 34
_PALETTE = ("#4a90d9", "#d9822b", "#888888", "#222222", "#dddddd")
_BAR, _ACCENT, _MUTED, _TEXT, _GRID = _PALETTE
_WIDTH = 900
_LABEL_X = 230
_PLOT_X = 240
_PLOT_W = 360
_VALUE_X = 610
_ROW_H = 22
_TOP = 28
_XML_INVALID = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_MAX_LISTED_VALUES = 8


@dataclass(frozen=True, slots=True)
class Chart:
    """One drawn chart plus how many inputs were skipped or cut."""

    svg: str
    not_drawn: int  # non-finite or missing points that were skipped
    not_shown: int  # valid bars dropped by the bar cap


@dataclass(frozen=True, slots=True)
class ReportFigure:
    """A figure for one report section. ``svg`` is empty when a cap replaced it with a note."""

    section_title: str
    title: str
    kind: str
    svg: str
    source_artifact: str
    caption: str


# --- text and number helpers --------------------------------------------------------------------
def clean(text: object, limit: int = MAX_LABEL_CHARS) -> str:
    """Drop XML-invalid characters and cut to ``limit`` characters ("..." marks the cut)."""
    value = _XML_INVALID.sub("", str(text))
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _num(value: float) -> str:
    text = f"{value:.2f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _val(value: float) -> str:
    """The value as shown to the reader: integers as integers, floats with four decimals."""
    return str(value) if isinstance(value, int) else f"{value:.4f}"


def _attr(value: object) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return _num(float(value))
    return escape(clean(value), quote=True)


def _el(tag: str, attrs: dict[str, object], text: str | None = None) -> str:
    if tag not in ALLOWED_ELEMENTS:
        raise ValueError(f"SVG element not allowed: {tag}")
    parts = []
    for name, value in attrs.items():
        if name not in ALLOWED_ATTRIBUTES:
            raise ValueError(f"SVG attribute not allowed: {name}")
        parts.append(f'{name}="{_attr(value)}"')
    head = " ".join([tag, *parts])
    if text is None:
        return f"<{head}/>"
    return f"<{head}>{escape(clean(text), quote=True)}</{tag}>"


def _label(x: float, y: float, text: str) -> str:
    return _el(
        "text",
        {"x": x, "y": y, "font-size": 11, "text-anchor": "end", "fill": _TEXT},
        clean(text, _VISIBLE_LABEL_CHARS),
    )


def _value_text(y: float, text: str) -> str:
    return _el(
        "text",
        {"x": _VALUE_X, "y": y, "font-size": 10, "text-anchor": "start", "fill": _MUTED},
        text,
    )


def _svg(title: str, rows: int, body: list[str]) -> str:
    height = _TOP + max(rows, 1) * _ROW_H + 10
    head = _el(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": _WIDTH,
            "height": height,
            "viewBox": f"0 0 {_WIDTH} {height}",
            "role": "img",
            "aria-label": title,
        },
    )
    heading = _el("text", {"x": 8, "y": 16, "font-size": 12, "fill": _TEXT}, title)
    return "\n".join([head[:-2] + ">", _el("title", {}, title), heading, *body, "</svg>"])


def _row_y(index: int) -> float:
    return _TOP + index * _ROW_H + _ROW_H / 2


def _scale(lo: float, hi: float):
    if hi <= lo:  # one value: draw it in the middle
        lo, hi = lo - 0.5, hi + 0.5
    return lambda v: _PLOT_X + (v - lo) / (hi - lo) * _PLOT_W


# --- charts -------------------------------------------------------------------------------------
def bar_chart(
    title: str, items: Sequence[tuple[str, float | None]], *, max_bars: int = MAX_BARS
) -> Chart:
    """Horizontal bars, one per ``(label, value)``, in the given order."""
    valid = [(label, value) for label, value in items if _finite(value)]
    shown = valid[: min(max_bars, MAX_BARS)]
    lo = min([0.0, *(v for _, v in shown)])
    hi = max([0.0, *(v for _, v in shown)])
    x = _scale(lo, hi)
    zero = x(0.0)
    body: list[str] = []
    for i, (label, value) in enumerate(shown):
        y = _row_y(i)
        left, right = sorted((zero, x(value)))
        body.append(_label(_LABEL_X, y + 4, label))
        body.append(
            _el(
                "rect",
                {"x": left, "y": y - 7, "width": right - left, "height": 14, "fill": _BAR},
            )
        )
        body.append(_value_text(y + 4, _val(value)))
    return Chart(_svg(title, len(shown), body), len(items) - len(valid), len(valid) - len(shown))


def error_bar_chart(title: str, items: Sequence[tuple[str, float | None, float | None]]) -> Chart:
    """A dot at the mean with a bar of +/- one standard deviation, one row per item."""
    valid = [
        (label, mean, std)
        for label, mean, std in items
        if _finite(mean) and _finite(std) and std >= 0
    ]
    shown = valid[:MAX_BARS]
    lo = min((m - s for _, m, s in shown), default=0.0)
    hi = max((m + s for _, m, s in shown), default=1.0)
    x = _scale(lo, hi)
    body: list[str] = []
    for i, (label, mean, std) in enumerate(shown):
        y = _row_y(i)
        body.append(_label(_LABEL_X, y + 4, label))
        body.append(
            _el(
                "line",
                {
                    "x1": x(mean - std),
                    "y1": y,
                    "x2": x(mean + std),
                    "y2": y,
                    "stroke": _BAR,
                    "stroke-width": 2,
                },
            )
        )
        for edge in (mean - std, mean + std):
            body.append(
                _el(
                    "line",
                    {
                        "x1": x(edge),
                        "y1": y - 4,
                        "x2": x(edge),
                        "y2": y + 4,
                        "stroke": _BAR,
                        "stroke-width": 1,
                    },
                )
            )
        body.append(_el("circle", {"cx": x(mean), "cy": y, "r": 3.5, "fill": _ACCENT}))
        body.append(_value_text(y + 4, f"{_val(mean)} ± {_val(std)}"))
    return Chart(_svg(title, len(shown), body), len(items) - len(valid), len(valid) - len(shown))


def dot_chart(
    title: str, rows: Sequence[tuple[str, Sequence[float | None]]], *, per_row_scale: bool = False
) -> Chart:
    """One row per entity with one dot per value. ``per_row_scale`` gives each row its own axis."""
    shown_rows = list(rows)[:MAX_BARS]
    clean_rows = [(label, [v for v in values if _finite(v)]) for label, values in shown_rows]
    not_drawn = sum(
        len(values) - len(ok) for (_, values), (_, ok) in zip(shown_rows, clean_rows, strict=True)
    )
    everything = [v for _, ok in clean_rows for v in ok]
    global_x = _scale(min(everything, default=0.0), max(everything, default=1.0))
    body: list[str] = []
    for i, (label, ok) in enumerate(clean_rows):
        y = _row_y(i)
        body.append(_label(_LABEL_X, y + 4, label))
        body.append(
            _el(
                "line",
                {
                    "x1": _PLOT_X,
                    "y1": y,
                    "x2": _PLOT_X + _PLOT_W,
                    "y2": y,
                    "stroke": _GRID,
                    "stroke-width": 1,
                },
            )
        )
        if not ok:
            continue
        x = _scale(min(ok), max(ok)) if per_row_scale else global_x
        for value in ok:
            body.append(
                _el("circle", {"cx": x(value), "cy": y, "r": 3, "fill": _BAR, "opacity": 0.8})
            )
        listed = (
            ", ".join(_val(v) for v in ok)
            if len(ok) <= _MAX_LISTED_VALUES
            else f"{_val(min(ok))} to {_val(max(ok))}"
        )
        body.append(_value_text(y + 4, listed))
    return Chart(_svg(title, len(clean_rows), body), not_drawn, 0)


# --- figures ------------------------------------------------------------------------------------
def make_figure(
    section_title: str, title: str, kind: str, chart: Chart, source_artifact: str
) -> ReportFigure:
    """Wrap a chart with a code-written caption (counts only, never a statistic)."""
    parts = [f"Source: {source_artifact}"]
    if chart.not_drawn:
        parts.append(f"{chart.not_drawn} point{'s' if chart.not_drawn != 1 else ''} not drawn")
    if chart.not_shown:
        parts.append(f"{chart.not_shown} more not shown")
    svg = chart.svg
    if len(svg.encode("utf-8")) > MAX_SVG_BYTES:
        svg = ""
        parts.append(f"figure not shown: larger than {MAX_SVG_BYTES // 1000} KB")
    return ReportFigure(section_title, title, kind, svg, source_artifact, "; ".join(parts))


def cap_figures(figures: Sequence[ReportFigure]) -> list[ReportFigure]:
    """Keep the first ``MAX_FIGURES`` figures; later ones become a note without an image."""
    return [
        f
        if i < MAX_FIGURES
        else replace(
            f, svg="", caption=f"figure not shown: more than {MAX_FIGURES} figures in this report"
        )
        for i, f in enumerate(figures)
    ]
