"""Approvals per agent, the role allow-list at execution, and the team-level paid-step rules."""

from __future__ import annotations

import pytest

from backend.agent.team import ConverseClientPool
from backend.agent.tools import ToolContext
from backend.errors import AuthorizationError, NotFoundError, ValidationError
from ml_engine.contracts.agent import CallState, SessionStatus
from tests.agent.team_support import (
    ALICE,
    PLAN,
    RecordingRunner,
    build_team,
    pending_card,
)
from tests.support.scripted_converse import (
    ScriptedFakeConverseClient,
    ScriptStep,
    text_turn,
    tool_turn,
)

BOB = type("P", (), {"user": "bob"})()


def _workers() -> list[dict]:
    return [{"label": "A", "brief": "x"}, {"label": "B", "brief": "y"}]


def _started(worker_steps, *, estimate_usd=2.0, **overrides):
    """A lead with two spawned (not yet run) workers; every worker uses ``worker_steps``."""
    runner = RecordingRunner()
    service, _, lead, _, _ = build_team(
        lead_steps=[tool_turn(PLAN, ("tu-sw", "start_workers", {"workers": _workers()}))],
        runner=runner,
        estimate_usd=estimate_usd,
        **overrides,
    )
    runner.bind(service.loop)
    clients: dict[str, ScriptedFakeConverseClient] = {}

    def factory(model_id: str) -> ScriptedFakeConverseClient:
        steps = worker_steps(model_id) if callable(worker_steps) else worker_steps
        return clients.setdefault(
            model_id, ScriptedFakeConverseClient([ScriptStep(t) for t in steps], model_id)
        )

    service.loop.clients = ConverseClientPool(lead, factory)
    mode = overrides.pop("mode", "supervised")
    sid = service.create_session(ALICE, "g", mode=mode, **_autopilot(mode)).session_id
    service.loop.run(sid, "h")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h")
    kids = service.store.load(sid).session.team.children
    return service, sid, kids, clients


def _autopilot(mode: str) -> dict:
    return {"autopilot_max_spend_usd": 9.0} if mode == "autopilot" else {}


def test_a_card_lives_in_the_member_and_is_decided_from_the_lead():
    service, sid, kids, _ = _started(
        [tool_turn(("t1", "train_stub", {"tag": "a"})), text_turn("ok")]
    )
    service.loop.run(kids[0], "hc")
    child = service.store.load(kids[0]).session
    approval = child.approvals[0]
    assert (approval.expires_at - approval.created_at).total_seconds() == 900
    assert service.get_session(ALICE, sid).pending_approvals == []  # not on the lead
    lane = next(la for la in service.get_session(ALICE, sid).team.lanes if la.agent_id == kids[0])
    assert [a.approval_id for a in lane.pending_approvals] == [approval.approval_id]
    with pytest.raises(AuthorizationError):
        service.decide_approval(
            BOB,
            sid,
            approval.approval_id,
            "approve",
            args_hash=approval.args_hash,
            agent_id=kids[0],
        )
    with pytest.raises(NotFoundError):
        service.decide_approval(
            ALICE,
            sid,
            approval.approval_id,
            "approve",
            args_hash=approval.args_hash,
            agent_id="ses_unknown",
        )
    view = service.decide_approval(
        ALICE, sid, approval.approval_id, "approve", args_hash=approval.args_hash, agent_id=kids[0]
    )
    assert view.session_id == sid  # the lead's view comes back
    assert service.store.load(kids[0]).session.status is SessionStatus.RUNNING


def test_a_member_card_expires_after_fifteen_minutes():
    service, sid, kids, _ = _started([tool_turn(("t1", "train_stub", {})), text_turn("ok")])
    service.loop.run(kids[0], "hc")
    approval = service.store.load(kids[0]).session.approvals[0]
    service._clock.advance(901)
    with pytest.raises(Exception, match=r"(?i)expired|no longer"):
        service.decide_approval(
            ALICE,
            sid,
            approval.approval_id,
            "approve",
            args_hash=approval.args_hash,
            agent_id=kids[0],
        )
    assert service.store.load(kids[0]).session.approvals[0].status.value == "expired"


def test_a_member_of_another_lead_is_not_reachable():
    service, _sid, kids, _ = _started([text_turn("ok")])
    other = service.create_session(ALICE, "second goal").session_id  # no team
    with pytest.raises(NotFoundError):
        service.decide_approval(ALICE, other, "apr_x", "approve", args_hash="h", agent_id=kids[0])


def test_unpriceable_paid_step_of_a_member_fails_closed_without_a_card():
    service, _sid, kids, _ = _started(
        [tool_turn(("t1", "train_stub", {})), text_turn("blocked")], estimate_usd=None
    )
    service.loop.run(kids[0], "hc")
    child = service.store.load(kids[0]).session
    assert child.approvals == []
    record = child.tool_calls[0]
    assert record.state is CallState.REFUSED and record.error_code == "TEAM_CALL_NOT_PRICED"


def test_the_same_paid_step_is_not_run_twice_in_a_team():
    service, sid, kids, _ = _started(
        [tool_turn(("t1", "train_stub", {"tag": "same"})), text_turn("ok")]
    )
    for kid in kids:
        service.loop.run(kid, "h")
    first = service.store.load(kids[0]).session
    approval = first.approvals[0]
    service.decide_approval(
        ALICE, sid, approval.approval_id, "approve", args_hash=approval.args_hash, agent_id=kids[0]
    )
    service.loop.run(kids[0], "h")
    # Worker B asked for the same tool with the same arguments; its card was made before A ran.
    second = service.store.load(kids[1]).session.approvals[0]
    service.decide_approval(
        ALICE, sid, second.approval_id, "approve", args_hash=second.args_hash, agent_id=kids[1]
    )
    service.loop.run(kids[1], "h")
    record = service.store.load(kids[1]).session.tool_calls[0]
    assert record.state is CallState.REFUSED and record.error_code == "TEAM_DUPLICATE_CALL"
    ledger = service.team.ledger_for(service.store.load(sid).session)
    assert ledger.costly == 1


def test_the_team_spend_cap_is_shared_between_members():
    service, sid, kids, _ = _started(
        lambda mid: [tool_turn(("t1", "train_stub", {"tag": mid})), text_turn("done")],
        estimate_usd=6.0,
    )
    service.team.ledger_for(service.store.load(sid).session)  # exists
    for kid in kids:
        service.loop.run(kid, "h")
    outcomes = []
    for kid in kids:
        approval = service.store.load(kid).session.approvals[0]
        service.decide_approval(
            ALICE, sid, approval.approval_id, "approve", args_hash=approval.args_hash, agent_id=kid
        )
        service.loop.run(kid, "h")
        outcomes.append(service.store.load(kid).session.tool_calls[0])
    # 6 USD each against a 10 USD team cap: the second is refused, not run.
    assert [r.state for r in outcomes] == [CallState.SUCCEEDED, CallState.REFUSED]
    assert outcomes[1].error_code == "LIMIT_REACHED"
    ledger = service.team.ledger_for(service.store.load(sid).session)
    assert ledger.spend == 6.0 and ledger.costly == 1


# ------------------------------------------------------------------ allow-list


def _names(service, session_id) -> set[str]:
    s = service.store.load(session_id).session
    return {
        d.name
        for d in service.loop._registry.definitions(
            lambda spec: service.loop._tool_allowed(s, spec)
        )
    }


def test_tool_lists_by_role():
    service, sid, kids, _ = _started([text_turn("ok")])
    lead = _names(service, sid)
    worker = _names(service, kids[0])
    assert {"start_workers", "get_worker_reports", "start_review"} <= lead
    assert not lead & {"submit_report", "submit_review", "get_review_evidence"}
    assert "submit_report" in worker and "train_stub" in worker
    assert not worker & {"start_workers", "start_review", "get_worker_reports", "submit_review"}


def test_team_tools_do_not_exist_when_teams_are_off():
    from tests.agent.test_service import _service

    service, _, _, _ = _service()
    sid = service.create_session(ALICE, "g").session_id
    names = _names(service, sid)
    assert not names & {"start_workers", "submit_report", "start_review", "submit_review"}


def test_a_worker_cannot_start_workers_even_by_naming_the_tool():
    service, sid, kids, _ = _started(
        [
            tool_turn(("t1", "start_workers", {"workers": _workers()})),
            text_turn("could not"),
        ]
    )
    service.loop.run(kids[0], "hc")
    child = service.store.load(kids[0]).session
    record = child.tool_calls[0]
    assert record.state is CallState.FAILED and record.error_code == "UNKNOWN_TOOL"
    assert child.approvals == [] and child.team.children == []
    # Nothing was spawned: the lead still has exactly its two workers.
    assert len(service.store.load(sid).session.team.children) == 2


def test_handlers_refuse_when_teams_are_off():
    service, *_ = build_team()
    spec = service.loop._registry.get("get_worker_reports")
    ctx = ToolContext(session=None, principal=None, services=None, team=None)
    with pytest.raises(ValidationError):
        spec.handler(ctx, spec.input_model())
