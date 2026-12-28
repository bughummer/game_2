"""Team settings, the additive Session.team contract, listing, cancel and resume of members."""

from __future__ import annotations

import json

import pytest

from backend.config import Settings
from backend.errors import ConflictError, NotFoundError
from ml_engine.contracts.agent import Session, SessionStatus, SessionSummary
from tests.agent.team_support import ALICE, PLAN, RecordingRunner, build_team, pending_card
from tests.agent.test_service import _settings
from tests.support.scripted_converse import tool_turn

WORKERS = [{"label": "A", "brief": "x"}, {"label": "B", "brief": "y"}]


def _started():
    runner = RecordingRunner()
    service, *_ = build_team(
        lead_steps=[tool_turn(PLAN, ("tu-sw", "start_workers", {"workers": WORKERS}))],
        runner=runner,
    )
    runner.bind(service.loop)
    sid = service.create_session(ALICE, "g").session_id
    service.loop.run(sid, "h")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h")
    return service, sid, service.store.load(sid).session.team.children


# ------------------------------------------------------------------ settings


def test_team_settings_default_off_and_parse_the_model_list():
    s = _settings()
    assert s.agent_team_enabled is False and s.agent_team_auto_wake is False
    assert s.agent_team_max_workers == 3 and s.agent_team_model_id_list == []
    s = _settings(agent_team_model_ids=" a.b.c , x.y.z,a.b.c,,q.r.s ")
    assert s.agent_team_model_id_list == ["a.b.c", "x.y.z", "q.r.s"]
    many = ",".join(f"v{i}.model.x" for i in range(10))
    assert len(_settings(agent_team_model_ids=many).agent_team_model_id_list) == 6


def _team_problems(**kw) -> list[str]:
    return [p for p in _settings(**kw).problems() if "TEAM" in p]


def test_team_settings_are_checked_only_when_teams_are_on():
    assert _team_problems(agent_team_model_ids="not valid!!") == []
    assert _team_problems(agent_team_enabled=True) == []
    assert _team_problems(agent_team_enabled=True, agent_team_model_ids="bad id") != []
    many = ",".join(f"v{i}.model.x" for i in range(8))
    assert any(
        "more than 6" in p
        for p in _team_problems(agent_team_enabled=True, agent_team_model_ids=many)
    )


def test_a_team_must_leave_a_runner_thread_free():
    problems = _team_problems(agent_team_enabled=True, agent_max_concurrent_sessions=2)
    assert any("MAX_ACTIVE_AGENTS" in p for p in problems)
    assert any("MAX_WORKERS" in p for p in problems)
    assert _team_problems(agent_team_enabled=True, agent_max_concurrent_sessions=4) == []
    assert any(
        "MAX_WORKERS" in p
        for p in Settings.model_validate(
            {**_settings().model_dump(), "agent_team_max_workers": 9}
        ).problems()
    )


# ------------------------------------------------------------------ contract


def test_session_team_is_additive_and_old_json_still_loads():
    service, sid, _kids = _started()
    raw = json.loads(service.store.load(sid).session.model_dump_json())
    raw.pop("team")
    assert Session.model_validate(raw).team is None  # an old document has no team field
    summary = {
        "schema_version": "1.0",
        **json.loads(
            SessionSummary(
                session_id="s",
                owner="o",
                status=SessionStatus.RUNNING,
                mode="supervised",
                experiment_ids=[],
                last_activity_at=service.store.load(sid).session.created_at,
                created_at=service.store.load(sid).session.created_at,
            ).model_dump_json()
        ),
    }
    summary.pop("team_role")
    assert SessionSummary.model_validate(summary).team_role is None
    # Rollback risk: the contract forbids unknown fields, so code without ``team`` rejects it.
    raw_with = json.loads(service.store.load(sid).session.model_dump_json())
    assert raw_with["team"]["role"] == "lead"


def test_list_shows_only_leads_but_members_stay_reachable():
    service, sid, kids = _started()
    assert [i.session_id for i in service.list_sessions(ALICE).items] == [sid]
    index = {s.session_id: s.team_role for s in service.store.list_all()}
    assert index[sid] == "lead" and {index[k] for k in kids} == {"worker"}
    assert service.store.load(kids[0]).session.team.lead_id == sid


# ------------------------------------------------------------------ cancel and resume


def test_cancel_of_the_lead_cancels_every_member():
    service, sid, kids = _started()
    view = service.cancel(ALICE, sid)
    assert view.status is SessionStatus.CANCELLED
    assert [service.store.load(k).session.status for k in kids] == [SessionStatus.CANCELLED] * 2


def test_a_member_can_be_resumed_from_the_lead_only_by_its_lead():
    service, sid, kids = _started()
    with service.store.transaction(kids[0]) as c:
        c.status = SessionStatus.WAITING_FOR_JOB
    view = service.resume(ALICE, sid, agent_id=kids[0])
    assert view.session_id == sid
    assert service.store.load(kids[0]).session.status is SessionStatus.RUNNING
    with pytest.raises(NotFoundError):
        service.resume(ALICE, sid, agent_id="ses_not_a_member")


def test_a_parked_lead_resumes_but_a_normal_waiting_session_still_asks_for_a_message():
    service, sid, _kids = _started()
    with service.store.transaction(sid) as lead:
        lead.status = SessionStatus.WAITING_FOR_USER
    with pytest.raises(ConflictError, match="send a message"):
        service.resume(ALICE, sid)
    with service.store.transaction(sid) as lead:
        lead.team.wake_pending = True
    service.resume(ALICE, sid)
    assert service.store.load(sid).session.team.wake_pending is False


def test_a_member_left_running_by_a_crash_is_not_recovered_alone_but_can_be_resumed():
    service, sid, kids = _started()
    runner = service.runner
    before = list(runner.kicked)
    # A crashed process leaves the member RUNNING with no lease; nothing restarts it by itself.
    assert service.store.load(kids[0]).session.status is SessionStatus.RUNNING
    service.resume(ALICE, sid, agent_id=kids[0])  # the owner can start it again
    assert runner.kicked == [*before, kids[0]]
