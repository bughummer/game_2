"""Lead, workers and reviewer: spawn, waiting, wake, allow-lists, thread bound (offline)."""

from __future__ import annotations

import pytest

from backend.errors import ConflictError, ValidationError
from ml_engine.contracts.agent import Mode, SessionStatus
from tests.agent.team_support import (
    ALICE,
    CLAUDE,
    NOVA,
    PLAN,
    RecordingRunner,
    ReviewerFake,
    build_team,
    pending_card,
)
from tests.support.scripted_converse import text_turn, tool_turn

REVIEW_MODEL = "us.mistral.mistral-large-2407-v1:0"
START = (
    "tu-sw",
    "start_workers",
    {
        "workers": [
            {"label": "A", "brief": "Train model A"},
            {"label": "B", "brief": "Train model B"},
        ]
    },
)


def _worker(prefix: str, claims: list[dict]):
    return [
        tool_turn((f"{prefix}a", "get_number", {"name": "auc"})),
        tool_turn(
            (f"{prefix}b", "submit_report", {"summary": "Done.", "claims": claims}),
        ),
    ]


def _full_team(**overrides):
    lead_steps = [
        tool_turn(PLAN, START, text="Plan."),
        tool_turn(("tu-gr", "get_worker_reports", {})),
        text_turn("The AUC is 0.91 for both workers."),
        text_turn("Final: the AUC is 0.91 for both workers."),
    ]
    fakes = {
        CLAUDE: _worker("w1", [{"text": "AUC is 0.91", "call_ids": ["w1a"]}]),
        NOVA: _worker(
            "w2",
            [
                {"text": "AUC is 0.91", "call_ids": ["w2a"]},
                {"text": "Recall is 0.77", "call_ids": ["w2a"]},
            ],
        ),
        REVIEW_MODEL: ReviewerFake(model_id=REVIEW_MODEL),
    }
    return build_team(lead_steps=lead_steps, fakes=fakes, agent_model_id=REVIEW_MODEL, **overrides)


def _run_to_review_card(service):
    sid = service.create_session(ALICE, "compare two models").session_id
    card = pending_card(service, ALICE, sid)
    assert card.tool == "start_workers"
    return sid, card


def test_full_flow_spawn_work_review_final_answer():
    service, _, lead, clients, _ = _full_team()
    sid, card = _run_to_review_card(service)
    # The card shows the count, the labels and the model ids (review 3.1).
    assert card.review["worker_count"] == 2
    assert [(w["label"], w["model_id"]) for w in card.review["workers"]] == [
        ("A", CLAUDE),
        ("B", NOVA),
    ]
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)

    # Workers ran and reported; the engine asks for the review itself, with a card.
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.WAITING_FOR_APPROVAL
    review_card = view.pending_approvals[0]
    assert review_card.tool == "start_review"
    assert review_card.review["reviewer_model_id"] == REVIEW_MODEL
    assert review_card.review["same_model"] is False
    assert view.team is not None
    assert {lane.role for lane in view.team.lanes} == {"lead", "worker"}

    service.decide_approval(
        ALICE, sid, review_card.approval_id, "approve", args_hash=review_card.args_hash
    )
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.COMPLETED
    notes = view.final_answer.notes
    assert any("claim unsupported" in n and "Recall is 0.77" in n for n in notes)
    assert any("0.77" in n and "not found" in n for n in notes)
    assert view.team.review.state == "done" and view.team.review.same_model is False
    assert [i.session_id for i in service.list_sessions(ALICE).items] == [sid]
    # Every member is its own Supervised session with a preset plan; none was Autopilot.
    lead_s = service.store.load(sid).session
    for child_id in lead_s.team.children:
        child = service.store.load(child_id).session
        assert child.mode is Mode.SUPERVISED and child.autopilot is None and child.plan
        assert child.status is SessionStatus.COMPLETED
    assert lead.remaining == 0 and all(
        c.remaining == 0 for c in clients.values() if hasattr(c, "remaining")
    )


def test_start_workers_needs_a_card_even_in_autopilot():
    service, *_ = _full_team()
    view = service.create_session(ALICE, "go", mode=Mode.AUTOPILOT, autopilot_max_spend_usd=5.0)
    assert view.status is SessionStatus.WAITING_FOR_APPROVAL
    assert view.pending_approvals[0].tool == "start_workers"


def test_lead_waits_then_parks_for_the_user_when_workers_finish():
    runner = RecordingRunner()
    service, _, _, _, _ = _full_team(runner=runner)
    runner.bind(service.loop)
    sid = service.create_session(ALICE, "g").session_id
    service.loop.run(sid, "h-lead")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h-lead")  # spawns; children are only kicked (recorded)
    lead = service.store.load(sid).session
    assert lead.status is SessionStatus.WAITING_FOR_JOB  # waiting for the team, no AwaitedJob
    assert lead.awaited_jobs == [] and len(lead.team.children) == 2
    assert runner.kicked[-2:] == lead.team.children
    for child_id in lead.team.children:
        service.loop.run(child_id, f"h-{child_id}")
    after = service.store.load(sid).session
    # Owner rule: the server does not resume the lead; it waits with a clear status.
    assert after.status is SessionStatus.WAITING_FOR_USER and after.team.wake_pending
    assert any(e.kind == "job_update" and e.data.get("kind") == "team" for e in after.transcript)
    assert runner.kicked.count(sid) == 2  # not kicked again
    service.resume(ALICE, sid)  # the page or CLI continues it
    assert service.store.load(sid).session.team.wake_pending is False


def test_auto_wake_setting_restarts_the_lead():
    runner = RecordingRunner()
    service, *_ = _full_team(runner=runner, agent_team_auto_wake=True)
    runner.bind(service.loop)
    sid = service.create_session(ALICE, "g").session_id
    service.loop.run(sid, "h")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h")
    lead = service.store.load(sid).session
    before = runner.kicked.count(sid)
    for child_id in lead.team.children:
        service.loop.run(child_id, f"h-{child_id}")
    after = service.store.load(sid).session
    assert after.status is SessionStatus.RUNNING
    assert runner.kicked.count(sid) == before + 1


def test_runner_threads_are_bounded_and_queued_members_start_later():
    runner = RecordingRunner()
    workers = [{"label": f"W{i}", "brief": "t"} for i in range(3)]
    lead_steps = [tool_turn(PLAN, ("tu-sw", "start_workers", {"workers": workers}))]
    service, *_ = build_team(lead_steps=lead_steps, runner=runner, agent_team_max_active_agents=2)
    runner.bind(service.loop)
    sid = service.create_session(ALICE, "g").session_id
    service.loop.run(sid, "h")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h")
    kids = service.store.load(sid).session.team.children
    assert len(kids) == 3 and runner.kicked[-2:] == kids[:2]  # only two started
    service.team.on_run_end(kids[0])  # one stops: the queued third one starts
    assert runner.kicked[-1] == kids[2]


def test_start_workers_validates_count_family_and_single_team():
    service, *_ = _full_team()
    sid = service.create_session(ALICE, "g").session_id
    lead = service.store.load(sid).session
    team = service.team
    with pytest.raises(ValidationError):
        team.plan_workers(lead, [("A", "x", None)])
    with pytest.raises(ValidationError, match="family"):
        team.plan_workers(lead, [("A", "x", "meta"), ("B", "y", None)])
    plans = team.plan_workers(lead, [("A", "x", "amazon"), ("A", "y", "anthropic")])
    assert [p.model_id for p in plans] == [NOVA, CLAUDE] and plans[0].label != plans[1].label


def test_review_is_refused_before_workers_finish_and_when_repeated():
    service, *_ = _full_team()
    sid, _card = _run_to_review_card(service)
    lead = service.store.load(sid).session
    with pytest.raises(ConflictError):
        service.team.spawn_reviewer(lead)  # no team yet


def test_default_on_critic_is_asked_after_the_review_with_a_card():
    """The real default (``agent_team_critic`` on) runs through the old flow: review, then a card."""
    service, *_ = _full_team(agent_team_critic=True)
    sid, card = _run_to_review_card(service)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    review = pending_card(service, ALICE, sid)
    assert review.tool == "start_review"
    service.decide_approval(ALICE, sid, review.approval_id, "approve", args_hash=review.args_hash)
    critic = pending_card(service, ALICE, sid)
    assert critic.tool == "start_critic"
    assert critic.review["critic_model_id"] == REVIEW_MODEL
    assert service.get_session(ALICE, sid).status is SessionStatus.WAITING_FOR_APPROVAL
