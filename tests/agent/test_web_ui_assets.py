"""Offline checks of the web chat panel assets (ml-assistant task 17.1, design C19; Req 12.10).

Text scans only: the files exist, never assign HTML markup, and call only routes that
``backend/api/routes/agent.py`` defines.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.api import static
from backend.api.routes import agent as agent_routes

UI = Path(__file__).resolve().parents[2] / "backend" / "api" / "ui"
JS = UI / "assistant.js"
CSS = UI / "assistant.css"

_HTML_SINKS = re.compile(
    r"\.(innerHTML|outerHTML)\s*\+?=|insertAdjacentHTML|document\.write|\bhtml\s*:"
)
_AGENT_PATH = re.compile(r"[`\"'](/agent/[^`\"'\s]*)")
_JS_PLACEHOLDER = re.compile(r"\$\{[^}]*\}")
_ROUTE_PLACEHOLDER = re.compile(r"\{[^}]*\}")


def _normalize(path: str, placeholder: re.Pattern[str]) -> str:
    return placeholder.sub("{}", path.split("?", 1)[0])


def test_assets_exist_and_are_not_empty():
    assert JS.read_text(encoding="utf-8").strip()
    assert CSS.read_text(encoding="utf-8").strip()


def test_no_html_assignment():
    assert not _HTML_SINKS.findall(JS.read_text(encoding="utf-8"))


def test_only_defined_agent_routes_are_called():
    defined = {_normalize(path, _ROUTE_PLACEHOLDER) for _, path, _ in agent_routes.routes()}
    called = {
        _normalize(p, _JS_PLACEHOLDER) for p in _AGENT_PATH.findall(JS.read_text(encoding="utf-8"))
    }
    assert called, "assistant.js calls no /agent/ route"
    assert called <= defined, sorted(called - defined)


def test_assistant_assets_are_in_the_served_allow_list():
    assert static._ASSETS["assistant.js"] == "text/javascript; charset=utf-8"
    assert static._ASSETS["assistant.css"] == "text/css; charset=utf-8"
    assert "secret.txt" not in static._ASSETS


def test_index_loads_assistant_assets_after_the_base_assets():
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert html.index("/ui/styles.css") < html.index("/ui/assistant.css")
    assert html.index("/ui/app.js") < html.index("/ui/assistant.js")


def test_team_lanes_use_only_text_nodes_and_the_team_routes():
    js = JS.read_text(encoding="utf-8")
    # The lane strip, the per-lane transcript read, a member's card decided through the lead,
    # the review panel and the Continue button are all in the page.
    for needle in (
        "as-lanes",
        "?agent=${encodeURIComponent(lane)}",
        "agent_id: agent",
        "body.agent_id = a._agent",
        "Independent review",
        "Waiting for you: the workers finished.",
        "teamDone",
    ):
        assert needle in js, needle
    assert not _HTML_SINKS.findall(js)
    # A team counts as finished only when the lead and every member are.
    assert "(!v.team || v.team.finished)" in js


def test_page_marks_unverified_claim_numbers_failed_reviews_and_204():
    js = JS.read_text(encoding="utf-8")
    for needle in (
        "unverified:",
        "The review did not finish",
        "es.readyState === EventSource.CLOSED",
    ):
        assert needle in js, needle
