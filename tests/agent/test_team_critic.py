"""The critic: asked for by code, a card in every mode, a packet of engine facts, advisory only."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.agent import critic as critic_mod
from backend.agent.converse import ConverseMessage, TextBlock, ToolDefinition
from backend.agent.tools import ToolContext
from backend.errors import ConflictError, ValidationError
from ml_engine.contracts.agent import (
    CallState,
    Plan,
    PlanStep,
    Session,
    SessionStatus,
    TeamInfo,
    ToolCallRecord,
    ToolClass,
    TranscriptEntry,
)
from tests.agent.team_support import (
    ALICE,
    CLAUDE,
    NOVA,
    PLAN,
    ReviewerFake,
    build_team,
    pending_card,
)
from tests.support.scripted_converse import RecordedRequest, text_turn, tool_turn

DEFAULT = "us.mistral.mistral-large-2407-v1:0"
WORKER_TEXT = "WORKER_PRIVATE_REASONING_8841"
LEAD_REASONING = "LEAD_PRIVATE_REASONING_5521"
START = (
    "tu-sw",
    "start_workers",
    {
        "workers": [
            {"label": "A", "brief": "BRIEF_ALPHA_TASK"},
            {"label": "B", "brief": "BRIEF_BETA_TASK"},
        ]
    },
)
_HTML_SINKS = re.compile(
    r"\.(innerHTML|outerHTML)\s*\+?=|insertAdjacentHTML|document\.write|\bhtml\s*:"
)
OBJECTION = "The score came from a single metric; a second one would test the pick."


class DualFake:
    """One client for the default model id: it answers as the reviewer or as the critic."""

    def __init__(self, verdicts: dict[str, str] | None = None, objection: str = OBJECTION) -> None:
        self.model_id = DEFAULT
        self.reviewer = ReviewerFake(model_id=DEFAULT)
        self.verdicts = verdicts or {}
        self.objection = objection
        self.requests: list[RecordedRequest] = []  # the critic's requests only

    def converse(
        self,
        *,
        system: str,
        messages: list[ConverseMessage],
        tools: list[ToolDefinition],
        max_tokens: int,
    ):
        if "submit_critique" not in {t.name for t in tools}:
            return self.reviewer.converse(
                system=system, messages=messages, tools=tools, max_tokens=max_tokens
            )
        self.requests.append(RecordedRequest(system, tuple(messages), tuple(tools), max_tokens))
        goal = messages[0].blocks[0]
        assert isinstance(goal, TextBlock)
        body = json.loads(goal.text[goal.text.index("{") :])["untrusted_data"]["data"]
        rows = body["checklist"]
        if len(self.requests) == 1:
            first = next((e["call_id"] for r in rows for e in r["evidence"]), None)
            if first:
                return tool_turn(
                    ("cv0", "get_critic_evidence", {"call_id": first}), model_id=DEFAULT
                )
        items = []
        for row in rows:
            if row["evidence"]:
                items.append(
                    {
                        "item": row["item"],
                        "verdict": self.verdicts.get(row["item"], "ok"),
                        "note": "Checked against the engine facts.",
                        "evidence_call_id": row["evidence"][0]["call_id"],
                    }
                )
            else:
                items.append({"item": row["item"], "verdict": "no_evidence", "note": ""})
        args = {"items": items, "strongest_objection": self.objection, "would_change_pick": "no"}
        return tool_turn(("cv-submit", "submit_critique", args), model_id=DEFAULT)


@pytest.fixture(autouse=True)
def _metric_evidence(monkeypatch):
    """The stub tool ``get_number`` stands in for ``get_comparison``: it feeds the metric item."""
    monkeypatch.setitem(
        critic_mod.EXTRACTORS["metric"], "get_number", lambda d: {"value": d.get("value")}
    )


def _worker(prefix: str, claims: list[dict]):
    return [
        tool_turn((f"{prefix}a", "get_number", {"name": "auc"}), text=WORKER_TEXT),
        tool_turn((f"{prefix}b", "submit_report", {"summary": "Done.", "claims": claims})),
    ]


def _flow(
    *,
    critic: bool = True,
    decide_critic: str | None = "approve",
    mode: str = "supervised",
    fake: DualFake | None = None,
    final_one: str = f"{LEAD_REASONING}: the AUC is 0.91.",
    final_two: str = "Final: the AUC is 0.91.",
    **kw: Any,
):
    fake = fake or DualFake()
    lead_steps = [
        tool_turn(PLAN, START, text="Plan."),
        tool_turn(("tu-gr", "get_worker_reports", {})),
        text_turn("The AUC is 0.91."),
        text_turn(final_one),
        text_turn(final_two),
    ]
    fakes = {
        CLAUDE: _worker("w1", [{"text": "AUC is 0.91", "call_ids": ["w1a"]}]),
        NOVA: _worker("w2", [{"text": "AUC is 0.91", "call_ids": ["w2a"]}]),
        DEFAULT: fake,
    }
    service, _, _lead, _clients, _ = build_team(
        lead_steps=lead_steps,
        fakes=fakes,
        agent_model_id=DEFAULT,
        agent_team_critic=critic,
        **kw,
    )
    extra = {"autopilot_max_spend_usd": 9.0} if mode == "autopilot" else {}
    sid = service.create_session(ALICE, "compare", mode=mode, **extra).session_id
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    review = pending_card(service, ALICE, sid)
    assert review.tool == "start_review"
    service.decide_approval(ALICE, sid, review.approval_id, "approve", args_hash=review.args_hash)
    if critic and decide_critic is not None:
        card = pending_card(service, ALICE, sid)
        assert card.tool == "start_critic"
        service.decide_approval(
            ALICE, sid, card.approval_id, decide_critic, args_hash=card.args_hash
        )
    return service, sid, fake


def _critic_session(service, sid):
    lead = service.store.load(sid).session
    return next(
        s
        for s in (service.store.load(c).session for c in lead.team.children)
        if s.team.role == "critic"
    )


def _engine_calls(service, sid, tool):
    lead = service.store.load(sid).session
    return [
        e
        for e in lead.transcript
        if e.kind == "tool_call" and e.data.get("by") == "engine" and e.data.get("tool") == tool
    ]


def test_critic_is_queued_by_code_once_and_the_card_shows_model_and_same_model():
    service, sid, fake = _flow(decide_critic=None)
    card = pending_card(service, ALICE, sid)
    assert card.tool == "start_critic"
    assert card.review["critic_model_id"] == DEFAULT
    assert card.review["same_model"] is False  # the scripted lead is no model of the default family
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    assert len(_engine_calls(service, sid, "start_critic")) == 1
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.COMPLETED
    assert view.team.critic.state == "done" and view.team.critic.same_model is False
    assert len(fake.requests) == 2  # read one packet call, then answered


def test_the_critic_needs_a_card_even_in_autopilot():
    service, sid, _ = _flow(decide_critic=None, mode="autopilot")
    card = pending_card(service, ALICE, sid)
    assert card.tool == "start_critic"
    assert service.get_session(ALICE, sid).status is SessionStatus.WAITING_FOR_APPROVAL


def test_a_declined_critic_is_stated_and_not_asked_again():
    service, sid, fake = _flow(decide_critic="reject")
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.COMPLETED
    assert view.team.critic.state == "none" and not fake.requests
    assert len(_engine_calls(service, sid, "start_critic")) == 1
    assert any("critic did not run" in n for n in view.final_answer.notes)


def test_setting_off_means_no_critic():
    service, sid, fake = _flow(critic=False, final_one="Final: the AUC is 0.91.")
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.COMPLETED
    assert not _engine_calls(service, sid, "start_critic") and not fake.requests
    assert view.team.critic.state == "none"
    assert not any("ritic" in n for n in view.final_answer.notes)
    lead = service.store.load(sid).session
    assert "start_critic" not in {
        d.name
        for d in service.loop._registry.definitions(lambda spec: service.team.allows(lead, spec))
    }


def test_packet_holds_engine_facts_but_no_uri_worker_text_or_reasoning():
    service, sid, fake = _flow()
    everything = json.dumps(
        [
            [getattr(b, "text", None) or getattr(b, "content", None) for b in m.blocks]
            for r in fake.requests
            for m in r.messages
        ],
        default=str,
    )
    critic = _critic_session(service, sid)
    stored = json.dumps(critic.team.packet) + critic.goal
    for text in (everything, stored):
        assert "s3://" not in text and "corp-bucket" not in text
        assert WORKER_TEXT not in text and LEAD_REASONING not in text
        assert "BRIEF_ALPHA_TASK" not in text and "BRIEF_BETA_TASK" not in text
        assert "Plan." not in text
    assert "[redacted-uri]" in json.dumps(critic.team.packet["calls"])
    rows = {r["item"]: r for r in critic.team.packet["checklist"]}
    assert set(rows) == set(critic_mod.CHECKLIST)
    assert rows["metric"]["status"] == "evidence"  # from the stub tool (see the fixture)
    assert rows["leakage"]["status"] == "no evidence" and rows["baseline"]["evidence"] == []
    assert rows["unverified_numbers"]["status"] == "evidence"
    assert {t.name for t in fake.requests[0].tools} == {"get_critic_evidence", "submit_critique"}


def _ctx(service, session):
    return ToolContext(session=session, principal=None, services=None, team=service.team)


def _submit(service, critic, items, **extra):
    spec = service.loop._registry.get("submit_critique")
    args = {"items": items, "strongest_objection": "Weak.", "would_change_pick": "unsure", **extra}
    return spec.handler(_ctx(service, critic), spec.input_model(**args))


def test_checklist_completeness_and_evidence_rules():
    service, sid, _ = _flow()
    critic = _critic_session(service, sid)
    rows = {r["item"]: r for r in critic.team.packet["checklist"]}
    metric_call = rows["metric"]["evidence"][0]["call_id"]
    number_call = critic_mod.NUMBER_CHECK_ID

    def answer(**over):
        base = {
            item: {"item": item, "verdict": "no_evidence", "note": ""}
            for item in critic_mod.CHECKLIST
        }
        base["metric"] = {
            "item": "metric",
            "verdict": "concern",
            "note": "One metric only.",
            "evidence_call_id": metric_call,
        }
        base["unverified_numbers"] = {
            "item": "unverified_numbers",
            "verdict": "ok",
            "note": "Checked.",
            "evidence_call_id": number_call,
        }
        base.update(over)
        return [v for v in base.values() if v is not None]

    out = _submit(service, critic, answer()).data["critique"]
    assert [i["item"] for i in out["items"]] == list(critic_mod.CHECKLIST)
    with pytest.raises(ValidationError, match=r"(?i)every checklist item"):
        _submit(service, critic, answer(leakage=None))  # one left out
    with pytest.raises(ValidationError, match=r"(?i)once"):
        _submit(service, critic, [*answer()[:5], answer()[0]])  # one twice
    with pytest.raises(ValidationError, match="no engine evidence"):
        _submit(  # the packet has nothing for leakage: only no_evidence is allowed
            service,
            critic,
            answer(leakage={"item": "leakage", "verdict": "ok", "evidence_call_id": metric_call}),
        )
    with pytest.raises(ValidationError, match="evidence_call_id"):
        _submit(service, critic, answer(metric={"item": "metric", "verdict": "concern"}))
    with pytest.raises(ValidationError, match="evidence_call_id"):
        _submit(  # another item's call is not this item's evidence
            service,
            critic,
            answer(metric={"item": "metric", "verdict": "ok", "evidence_call_id": number_call}),
        )
    with pytest.raises(ValidationError, match="evidence_call_id"):
        _submit(  # a call that is not in the packet at all
            service,
            critic,
            answer(metric={"item": "metric", "verdict": "ok", "evidence_call_id": "tu-gr"}),
        )
    with pytest.raises(ValidationError, match="takes no evidence"):
        _submit(
            service,
            critic,
            answer(
                metric={
                    "item": "metric",
                    "verdict": "no_evidence",
                    "evidence_call_id": metric_call,
                }
            ),
        )


def test_evidence_tool_serves_only_packet_calls():
    service, sid, _ = _flow()
    critic = _critic_session(service, sid)
    spec = service.loop._registry.get("get_critic_evidence")
    call_id = next(iter(critic.team.packet["calls"]))
    out = spec.handler(_ctx(service, critic), spec.input_model(call_id=call_id))
    assert "untrusted_data" in out.data["result"]
    for bad in ("tu-gr", "w1a-not", "ses_other"):
        with pytest.raises(ValidationError):
            spec.handler(_ctx(service, critic), spec.input_model(call_id=bad))


def test_numbers_in_notes_that_no_engine_result_holds_are_marked():
    service, sid, _ = _flow()
    critic = _critic_session(service, sid)
    metric_call = critic.team.packet["checklist"][3]["evidence"][0]["call_id"]
    items = [
        {"item": i, "verdict": "no_evidence", "note": ""}
        for i in critic_mod.CHECKLIST
        if i != "metric"
    ]
    items.append(
        {
            "item": "metric",
            "verdict": "concern",
            "note": "AUC 0.91 but the second metric is 0.4421.",
            "evidence_call_id": metric_call,
        }
    )
    out = _submit(
        service, critic, items, strongest_objection="The gap to 0.7731 is not shown."
    ).data["critique"]
    metric = next(i for i in out["items"] if i["item"] == "metric")
    assert metric["unverified_numbers"] == ["0.4421"]  # 0.91 is an engine number
    assert out["objection_unverified_numbers"] == ["0.7731"]


def test_concerns_reach_the_final_notes_even_if_the_lead_ignores_them():
    service, sid, _ = _flow(fake=DualFake(verdicts={"metric": "concern"}))
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.COMPLETED
    notes = view.final_answer.notes
    assert any(n.startswith("Critic concern (metric)") for n in notes)
    assert any("strongest objection" in n and OBJECTION in n for n in notes)
    assert any(n.startswith("Critic: no engine evidence for") for n in notes)
    lead = service.store.load(sid).session
    entry = next(e for e in lead.transcript if e.data.get("kind") == "critic")
    assert entry.kind == "job_update"  # the lead read the critique as an entry of its own
    assert entry.data["critique"]["strongest_objection"] == OBJECTION
    assert [s.text for s in lead.final_answer.sentences] == ["Final: the AUC is 0.91."]  # not hers


def test_the_critic_cannot_change_the_pick_or_start_agents():
    service, sid, _ = _flow()
    critic = _critic_session(service, sid)
    lead = service.store.load(sid).session
    assert critic.mode.value == "supervised" and critic.autopilot is None
    names = {
        d.name
        for d in service.loop._registry.definitions(lambda spec: service.team.allows(critic, spec))
    }
    assert names == {"get_critic_evidence", "submit_critique"}
    spec = service.loop._registry.get("start_critic")
    with pytest.raises(ConflictError):  # a second critic is refused whoever asks
        service.team.spawn_critic(lead)
    assert not service.team.allows(critic, spec)
    assert lead.final_answer is not None  # the lead, not the critic, wrote the answer


def test_the_critics_budget_is_counted_once_in_the_ledger():
    service, sid, _ = _flow()
    lead = service.store.load(sid).session
    members = [service.store.load(c).session for c in lead.team.children]
    ledger = service.team.ledger_for(lead)
    own = lead.counters.converse_turns + sum(m.counters.converse_turns for m in members)
    assert ledger.turns == own  # each turn once, the critic's included
    critic = next(m for m in members if m.team.role == "critic")
    assert critic.counters.converse_turns == 2
    assert ledger.costly == 0 and ledger.spend == 0.0  # no paid step: nothing counted twice
    assert ledger.pending_work() is False


def _session_with(tool: str, data: dict, call_id: str = "c1") -> Session:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    view = {"untrusted_data": {"tool_call_id": call_id, "tool": tool, "data": data}}
    return Session(
        session_id="ses_x",
        owner="alice",
        created_at=now,
        updated_at=now,
        last_activity_at=now,
        status=SessionStatus.RUNNING,
        limits=_limits(),
        goal="g",
        plan=Plan(steps=[PlanStep(text="x")], accepted_at=now),
        tool_calls=[
            ToolCallRecord(
                tool_call_id=call_id,
                turn=1,
                tool=tool,
                arguments={"experiment_id": "exp_1"},
                args_hash="h",
                tool_class=ToolClass.READ,
                state=CallState.SUCCEEDED,
            )
        ],
        transcript=[
            TranscriptEntry(
                seq=1,
                at=now,
                kind="tool_result",
                tool_call_id=call_id,
                data={"model_view": view},
            )
        ],
        team=TeamInfo(role="lead", lead_id="ses_x", label="Lead"),
    )


def _limits():
    from ml_engine.contracts.agent import SessionLimits

    return SessionLimits(
        max_converse_turns=40,
        max_tool_calls=60,
        max_costly_tool_calls=10,
        max_estimated_spend_usd=10,
        max_active_seconds=7200,
        max_repeated_identical_calls=3,
    )


def test_the_checklist_is_fed_by_engine_results_and_says_no_evidence_otherwise():
    comparison = {
        "primary_metric": "roc_auc",
        "problem_type": "binary_classification",
        "direction": "maximize",
        "best_model": "xgboost",
        "best_score": 0.91,
        "succeeded_count": 3,
        "failed_count": 0,
        "cross_validation": {"scheme": "stratified", "folds": 5, "test_row_count": 200},
        "test_evaluation": {"runs": [{"model_name": "xgboost"}]},
        "models": [
            {"model_name": "dummy_prior", "primary_score": 0.5, "feature_count": 12},
            {"model_name": "xgboost", "primary_score": 0.91, "feature_count": 12},
        ],
    }
    lead = _session_with("get_comparison", comparison)
    found, calls = critic_mod.collect([("Lead", lead)])
    rows = critic_mod.checklist(found, None)
    by_item = {r["item"]: r for r in rows}
    baseline = by_item["baseline"]["evidence"][0]["facts"]
    assert baseline["baseline_models"] == ["dummy_prior"] and baseline["models_compared"] == 2
    split = by_item["split"]["evidence"][0]["facts"]
    assert split["cv_folds"] == 5 and split["test_evaluation_present"] is True
    assert by_item["metric"]["evidence"][0]["facts"]["primary_metric"] == "roc_auc"
    assert by_item["fair_comparison"]["evidence"][0]["facts"]["feature_counts"] == [12]
    assert by_item["leakage"]["status"] == "no evidence"  # nothing ran a leakage screen
    assert by_item["unverified_numbers"]["status"] == "no evidence"
    assert "c1" in calls
    pick = critic_mod.pick_facts(found, "We pick xgboost for its score.")
    assert pick["best_named_in_answer"] == ["xgboost"]
    assert pick["engine_best"][0]["best_score"] == 0.91


def test_leakage_evidence_comes_from_the_screen_and_the_training_call():
    screen = _session_with("get_leakage_findings", {"findings": [{}, {}], "checks_executed": ["a"]})
    found, _ = critic_mod.collect([("Lead", screen)])
    assert found["leakage"][0]["facts"] == {
        "leakage_findings": 2,
        "feature_risks": 0,
        "checks_reported": True,
        "checks_executed": 1,
        "checks_skipped": 0,
    }
    training = _session_with(
        "start_training",
        {"evaluation_mode": "cv", "cv_folds": 5, "unresolved_leakage_warnings": [{"a": "b"}]},
    )
    found, _ = critic_mod.collect([("Lead", training)])
    assert found["leakage"][0]["facts"] == {"unresolved_leakage_warnings": 1}
    assert found["split"][0]["facts"]["evaluation_mode"] == "cv"


@pytest.mark.parametrize(
    ("ids", "lead_model", "worker_models", "expected", "same"),
    [
        ([CLAUDE, NOVA], CLAUDE, [CLAUDE], NOVA, False),  # another family is configured
        ([CLAUDE, NOVA], CLAUDE, [NOVA], DEFAULT, False),  # none left: the default, new family
        ([CLAUDE], CLAUDE, [CLAUDE], "us.anthropic.claude-haiku", True),  # same family: flagged
    ],
)
def test_critic_model_prefers_another_family_else_flags_same_model(
    ids, lead_model, worker_models, expected, same
):
    default = "us.anthropic.claude-haiku" if expected.endswith("haiku") else DEFAULT
    service, *_ = build_team(team_models=",".join(ids), agent_model_id=default)
    lead = _session_with("get_comparison", {})
    lead.team = lead.team.model_copy(update={"model_id": lead_model})
    workers = []
    for model in worker_models:
        worker = _session_with("get_comparison", {})
        worker.team = worker.team.model_copy(update={"role": "worker", "model_id": model})
        workers.append(worker)
    assert service.team.critic_model(lead, workers) == (expected, same)


# ------------------------------------------------------------------ settings, contracts, page

ROOT = Path(__file__).resolve().parents[2]
_JS_TEXT = (ROOT / "backend" / "api" / "ui" / "assistant.js").read_text(encoding="utf-8")


def test_critic_setting_defaults_on_and_is_documented():
    from tests.agent.test_service import _settings

    assert _settings().agent_team_critic is True  # only acts when teams are on
    assert _settings(agent_team_critic=False).agent_team_critic is False
    env = (ROOT / "infra" / "server" / "ml-factory.env.example").read_text(encoding="utf-8")
    assert "ML_FACTORY_AGENT_TEAM_CRITIC=true" in env
    readme = (ROOT / "infra" / "server" / "README.md").read_text(encoding="utf-8")
    assert "ML_FACTORY_AGENT_TEAM_CRITIC" in readme and "start_critic" in readme


def test_contracts_are_additive_for_the_critic():
    from backend.agent.view import CriticView, TeamView
    from ml_engine.contracts.agent import SessionSummary

    plain = TeamInfo(role="lead", lead_id="x", label="Lead")
    assert plain.critic_state == "none" and plain.critique is None  # old JSON still loads
    assert TeamInfo(role="critic", lead_id="x", label="Critic").role == "critic"
    assert "critic" in TeamView.model_fields and SessionSummary.model_fields["team_role"]
    assert {"state", "same_model", "items", "strongest_objection", "would_change_pick"} <= set(
        CriticView.model_fields
    )


def test_the_view_carries_every_checklist_row_and_the_page_reads_the_same_fields():
    service, sid, _ = _flow(fake=DualFake(verdicts={"metric": "concern"}))
    critic = service.get_session(ALICE, sid).team.critic
    assert [i["item"] for i in critic.items] == list(critic_mod.CHECKLIST)
    assert {i["item"] for i in critic.items if i["verdict"] == "concern"} == {"metric"}
    assert critic.strongest_objection == OBJECTION and critic.would_change_pick == "no"
    for field in (
        "t.critic",
        "c.items",
        "x.verdict",
        "x.note",
        "x.unverified_numbers",
        "c.strongest_objection",
        "c.would_change_pick",
        "c.same_model",
        "objection_unverified_numbers",
    ):
        assert field in _JS_TEXT, field
    for item in critic_mod.CHECKLIST:
        assert f"{item}:" in _JS_TEXT  # every fixed row has page text


def test_critic_panel_uses_text_nodes_known_routes_and_parses():
    assert not _HTML_SINKS.findall(_JS_TEXT)
    for needle in (
        "renderCritic",
        "Strongest objection",
        "advisory",
        "⚠ unverified:",
        "as-concern",
    ):
        assert needle in _JS_TEXT, needle
    assert "as-concern" in (ROOT / "backend" / "api" / "ui" / "assistant.css").read_text(
        encoding="utf-8"
    )
    # No new route: the page reads the critic from the session view it already polls.
    from backend.api.routes import agent as agent_routes

    paths = {path for _, path, _ in agent_routes.routes()}
    assert not any("critic" in p for p in paths)
    esprima = pytest.importorskip("esprima")  # dev tool, not a dependency; skipped when absent
    esprima.parseScript(_JS_TEXT)


# ------------------------------------------------------------------ review fixes (S1-S5, N1-N4)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _facts(tool: str, data: dict, item: str) -> dict | None:
    """The facts the extractor of ``item`` builds from one engine result (``None``: no evidence)."""
    found, _ = critic_mod.collect([("Lead", _session_with(tool, data))])
    return found[item][0]["facts"] if found[item] else None


def _comparison_report(**over: Any) -> dict:
    from ml_engine.contracts.comparison import ComparisonReport, ModelComparisonEntry
    from ml_engine.contracts.cv import (
        CvComparisonInfo,
        CvScheme,
        EvaluationMode,
        TestEvaluationReport,
        TestRunResult,
    )

    entries = [
        ModelComparisonEntry(
            model_name=name,
            display_name=name,
            status="COMPLETED",
            primary_score=score,
            feature_count=12,
            test_metrics={"roc_auc": score},
        )
        for name, score in (("dummy_prior", 0.5), ("xgboost", 0.91))
    ]
    base = {
        "experiment_id": "exp_1",
        "generated_at": NOW,
        "problem_type": "binary_classification",
        "primary_metric": "roc_auc",
        "direction": "maximize",
        "best_model": "xgboost",
        "best_score": 0.91,
        "models": entries,
        "succeeded_count": 2,
        "cross_validation": CvComparisonInfo(scheme=CvScheme.KFOLD, folds=5, test_row_count=200),
        "test_evaluation": TestEvaluationReport(
            experiment_id="exp_1",
            generated_at=NOW,
            evaluation_mode=EvaluationMode.CV,
            test_row_count=200,
            primary_metric="roc_auc",
            model_source="refit_model",
            runs=[TestRunResult(model_name="xgboost", status="completed")],
        ),
    }
    return ComparisonReport(**{**base, **over}).model_dump(mode="json")


def test_extractors_read_the_real_comparison_report():
    data = _comparison_report()
    baseline = _facts("get_comparison", data, "baseline")
    assert baseline["baseline_models"] == ["dummy_prior"] and baseline["best_model"] == "xgboost"
    split = _facts("get_comparison", data, "split")
    assert split["cv_scheme"] == "kfold" and split["cv_folds"] == 5
    assert split["test_row_count"] == 200 and split["test_evaluation_models"] == 1
    assert split["models_with_test_metrics"] == 2 and split["test_evaluation_present"] is True
    metric = _facts("get_comparison", data, "metric")
    assert metric["primary_metric"] == "roc_auc" and metric["direction"] == "maximize"
    assert metric["problem_type"] == "binary_classification"
    fair = _facts("get_comparison", data, "fair_comparison")
    assert fair["feature_counts"] == [12] and fair["succeeded"] == 2 and fair["cv_folds"] == 5


def test_extractor_reads_the_real_leakage_report():
    from ml_engine.contracts.leakage import (
        LeakageFinding,
        LeakageReport,
        LeakageRiskLevel,
        RecommendedAction,
        Severity,
    )

    finding = LeakageFinding(
        feature="churn_copy",
        rule="duplicate_of_target",
        severity=Severity.CRITICAL,
        risk_level=LeakageRiskLevel.CONFIRMED_DUPLICATE,
        explanation="Identical to the target.",
        recommended_action=RecommendedAction.STRONGLY_CONSIDER_EXCLUDING,
    )
    report = LeakageReport(
        experiment_id="exp_1",
        generated_at=NOW,
        target_column="y",
        findings=[finding],
        checks_executed=["a", "b"],
        checks_skipped={"c": "no time column"},
    )
    facts = _facts("get_leakage_findings", report.model_dump(mode="json"), "leakage")
    assert facts == {
        "leakage_findings": 1,
        "feature_risks": 0,
        "checks_reported": True,
        "checks_executed": 2,
        "checks_skipped": 1,
    }


def test_extractor_reads_the_real_preflight_check():
    from backend.schemas import PreflightCheck

    check = PreflightCheck(
        experiment_id="exp_1",
        ready=True,
        unresolved_leakage_warnings=[{"warning_id": "w1", "feature": "f"}],
    )
    facts = _facts("preflight_check", check.model_dump(mode="json"), "leakage")
    assert facts == {"unresolved_leakage_warnings": 1}


def test_extractor_reads_the_real_free_form_result_and_ignores_an_empty_baseline():
    from ml_engine.contracts.free_form import FreeFormResult

    def run(baseline: dict) -> dict:
        result = FreeFormResult(
            run_id="r1",
            experiment_id="exp_1",
            status="completed",
            generated_at=NOW,
            content_hash="h",
            naive_baseline=baseline,
        )
        return {"status": "completed", "result": result.model_dump(mode="json")}

    assert _facts("get_free_form_run", run({}), "baseline") is None  # S2: {} is no evidence
    facts = _facts("get_free_form_run", run({"rmse": 3.2}), "baseline")
    assert facts == {"naive_baseline": {"rmse": 3.2}}


def test_holdout_and_validation_have_their_own_facts_and_need_a_completed_status():
    from types import SimpleNamespace

    from backend.api.views import holdout_summary
    from ml_engine.contracts.validation import ValidationReport

    def holdout(status: str) -> dict:
        return holdout_summary(
            SimpleNamespace(
                evaluation_id="ev1",
                status=status,
                dataset_uri="s3://b/k",
                requested_at=NOW,
                failure_message=None,
                other_evaluation_ids=[],
                report=None,
            )
        )

    done = _facts("get_holdout_evaluation", holdout("completed"), "split")
    assert done == {"holdout_evaluation_completed": True, "status": "completed"}
    running = _facts("get_holdout_evaluation", holdout("running"), "split")
    assert running["holdout_evaluation_completed"] is False
    assert _facts("get_holdout_evaluation", {}, "split") is None

    report = ValidationReport(
        validation_id="v1",
        experiment_id="exp_1",
        generated_at=NOW,
        problem_type="binary_classification",
        target_column="y",
        dataset_uri="s3://b/k",
        file_format="csv",
        labels_present=True,
        row_count=10,
    )
    validation = {
        "validation_id": "v1",
        "status": "completed",
        "report": report.model_dump(mode="json"),
    }
    facts = _facts("get_validation", validation, "split")
    assert facts == {
        "validation_completed": True,
        "validation_labels_present": True,
        "status": "completed",
    }  # not a holdout flag
    assert _facts("get_validation", {"status": "running"}, "split")["validation_completed"] is False


def test_only_the_latest_comparison_per_experiment_counts():
    old = _session_with("get_comparison", _comparison_report(best_model="old_model"), "c-old")
    new = _session_with("get_comparison", _comparison_report(best_model="xgboost"), "c-new")
    old.tool_calls[0] = old.tool_calls[0].model_copy(update={"finished_at": NOW})
    new.tool_calls[0] = new.tool_calls[0].model_copy(
        update={"finished_at": datetime(2026, 1, 2, tzinfo=UTC)}
    )
    both = old.model_copy(
        update={
            "tool_calls": [*new.tool_calls, *old.tool_calls],  # the newer one comes first
            "transcript": [*new.transcript, *old.transcript],
        }
    )
    found, calls = critic_mod.collect([("Lead", both)])
    assert [e["call_id"] for e in found["baseline"]] == ["c-new"]
    assert [e["call_id"] for e in found["metric"]] == ["c-new"] and set(calls) == {"c-new"}
    assert critic_mod.pick_facts(found, "")["engine_best"][0]["best_model"] == "xgboost"


def _lead_with_children(calls: list[ToolCallRecord], text: str = "") -> Session:
    lead = _session_with("get_number", {})
    entries = list(lead.transcript)
    if text:
        entries.append(TranscriptEntry(seq=9, at=NOW, kind="assistant_text", text=text))
    return lead.model_copy(
        update={
            "tool_calls": calls,
            "transcript": entries,
            "team": TeamInfo(role="lead", lead_id="ses_x", label="Lead", children=["ses_c"]),
        }
    )


def _start_critic(state: CallState, error_code: str | None = None) -> ToolCallRecord:
    return ToolCallRecord(
        tool_call_id="sc1",
        turn=1,
        tool="start_critic",
        arguments={},
        args_hash="h",
        tool_class=ToolClass.COSTLY,
        state=state,
        error_code=error_code,
    )


def test_a_failed_critic_start_is_not_called_declined():
    service, *_ = build_team(agent_team_critic=True)
    failed = _lead_with_children([_start_critic(CallState.FAILED, "model_unavailable")])
    notes = service.team.critic_notes(failed)
    assert notes == [
        "The critic could not start (model_unavailable), so the pick was not argued against."
    ]
    assert not any("declined" in n for n in notes)
    for state in (CallState.REJECTED, CallState.REFUSED):
        declined = _lead_with_children([_start_critic(state)])
        assert any("(declined)" in n for n in service.team.critic_notes(declined))
    # a failed start is not asked for again either
    service.team.ledger_for = lambda s: type("L", (), {"pending_work": lambda self: False})()
    assert service.team.final_gate(failed) is None


def test_the_critic_packet_gets_a_count_not_the_leads_own_numbers():
    service, *_ = build_team(agent_team_critic=True)
    lead = _lead_with_children([], text="The AUC is 0.7342 and the gain is 12.5 points.")
    packet = service.team.build_critic_packet(lead)
    row = next(r for r in packet["checklist"] if r["item"] == "unverified_numbers")
    facts = row["evidence"][0]["facts"]
    assert facts["lead_answer_unverified_count"] >= 1 and "in_lead_answer" not in facts
    stored = json.dumps(packet, default=str) + critic_mod.critic_goal(packet)
    assert "0.7342" not in stored and "12.5" not in stored


def test_a_second_critic_start_inside_the_lock_is_refused_and_leaves_no_child():
    service, sid, _ = _flow(decide_critic=None)
    before = service.store.load(sid).session
    with service.store.transaction(sid) as locked:
        locked.team.critic_state = "done"  # another start won the race after the check
    service.team._check_can_critic = lambda lead: None  # the unlocked check was already passed
    with pytest.raises(ConflictError):
        service.team.spawn_critic(before)
    after = service.store.load(sid).session
    assert after.team.critic_state == "done"
    assert after.team.children == before.team.children  # the discarded child is not kept


def test_the_critic_panel_cache_is_cleared_when_the_panel_hides():
    # The panel code is shared with the plan critic (``S.keys[name]``); the team hide clears both.
    assert _JS_TEXT.count("delete S.keys.critic") == 1
    assert _JS_TEXT.count("delete S.keys[name]") == 1
    assert _JS_TEXT.count("delete S.keys.planCritic") == 1
