"""Fixes from docs/code_review.md: wake-up race, limit raise, reviewer tools, evidence, ledger."""

from __future__ import annotations

import threading

import pytest

from backend.errors import ValidationError
from ml_engine.contracts.agent import SessionStatus
from tests.agent.team_support import ALICE, PLAN, RecordingRunner, build_team, pending_card
from tests.support.scripted_converse import tool_turn

WORKERS = [{"label": "A", "brief": "x"}, {"label": "B", "brief": "y"}]


def _lead_with_card(**overrides):
    runner = RecordingRunner()
    service, *_ = build_team(
        lead_steps=[tool_turn(PLAN, ("tu-sw", "start_workers", {"workers": WORKERS}))],
        runner=runner,
        **overrides,
    )
    runner.bind(service.loop)
    sid = service.create_session(ALICE, "g").session_id
    service.loop.run(sid, "h")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    return service, sid, runner


def test_a_worker_failing_while_the_lead_decides_to_wait_still_wakes_the_lead():
    """Must-fix 1. The last member fails (no merge into the lead, so no lead lock was taken)
    right after the lead decided to wait and before it saved ``waiting_for_job``."""
    service, sid, _ = _lead_with_card()
    team = service.team
    real = team.lead_pause_decision
    workers: list[threading.Thread] = []

    def decide_then_race(s):
        decision = real(s)
        if decision == "wait" and not workers:
            members = service.store.load(sid).session.team.children

            def finish_all() -> None:
                for member in members:
                    with service.store.transaction(member) as child:
                        child.status = SessionStatus.FAILED
                    team.on_run_end(member)

            thread = threading.Thread(target=finish_all)
            workers.append(thread)
            thread.start()
            thread.join(0.5)  # a lead lock held by the caller keeps this thread waiting
        return decision

    team.lead_pause_decision = decide_then_race
    service.loop.run(sid, "h")
    assert workers
    workers[0].join(15)
    assert not workers[0].is_alive()
    lead = service.store.load(sid).session
    assert lead.status is SessionStatus.WAITING_FOR_USER, lead.status
    assert lead.team.wake_pending


def test_raising_a_limit_on_the_lead_reaches_the_ledger_and_the_members():
    """Must-fix 2."""
    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    lead = service.store.load(sid).session
    kids = lead.team.children
    ledger = service.team.ledger_for(lead)
    with service.store.transaction(sid) as s:
        s.limits = s.limits.model_copy(update={"max_converse_turns": 2})
    ledger.limits = ledger.limits.model_copy(update={"max_converse_turns": 2})
    ledger.turns = 2
    assert ledger.stop() is not None
    with service.store.transaction(sid) as s:
        s.status = SessionStatus.WAITING_FOR_USER
        s.transcript.append(
            type(s.transcript[0])(
                seq=s.next_seq,
                at=s.updated_at,
                kind="limit_stop",
                text="limit",
                data={"limit": "max_converse_turns"},
            )
        )
        s.next_seq += 1
    service.continue_after_limit(ALICE, sid, "max_converse_turns", 10)
    raised = service.store.load(sid).session.limits.max_converse_turns
    assert raised == 12
    assert ledger.limits.max_converse_turns == 12 and ledger.stop() is None
    for kid in kids:
        assert service.store.load(kid).session.limits.max_converse_turns == 12


def test_the_ledger_is_saved_after_the_session_lock_is_released():
    """Should-fix 9: the S3 write of a reservation does not happen under the member's lock."""
    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    lead = service.store.load(sid).session
    kid = lead.team.children[0]
    team = service.team
    held_during_write: list[bool] = []
    real_put = service.store.put_team_ledger

    def probe(lead_id, data):
        lock = service.store._lock(kid)
        free = lock.acquire(blocking=False)
        if free:
            lock.release()
        held_during_write.append(not free)
        return real_put(lead_id, data)

    service.store.put_team_ledger = probe
    with service.store.transaction(kid) as child:
        assert team.reserve(child, "train_stub", "h1", 1.0) is None
        assert not held_during_write  # nothing was written while the member's lock is held
    team.flush_dirty()
    assert held_during_write == [False]
    assert service.store.get_team_ledger(sid)["spend"] == 1.0


def test_reviewer_may_use_only_the_reviewer_tools():
    """Should-fix 4."""
    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    lead = service.store.load(sid).session
    reviewer_like = lead.model_copy(deep=True)
    reviewer_like.team = reviewer_like.team.model_copy(update={"role": "reviewer"})
    allowed = {
        spec_name
        for spec_name in service.loop._registry.names()
        if service.team.allows(reviewer_like, service.loop._registry.get(spec_name))
    }
    assert allowed == {"get_review_evidence", "submit_review"}


@pytest.mark.parametrize("cited", [True, False])
def test_supported_needs_evidence_cited_by_that_claim(cited):
    """Should-fix 5, checked on the verdict handler with a hand-made packet."""
    from ml_engine.contracts.agent import (
        CallState,
        Plan,
        PlanStep,
        Session,
        TeamInfo,
        ToolCallRecord,
        ToolClass,
    )
    from tests.agent.team_support import T0

    service, sid, _ = _lead_with_card()
    packet = {
        "wk": {
            "label": "A",
            "claims": [
                {"claim_id": "c1", "text": "t", "call_ids": ["w1a"], "unverified_numbers": []}
            ],
            "calls": {
                "w1a": {"tool": "get_number", "view": {}},
                "w1b": {"tool": "get_number", "view": {}},
            },
        }
    }
    reads = [
        ToolCallRecord(
            tool_call_id=f"r{i}",
            turn=1,
            tool="get_review_evidence",
            arguments={"agent_id": "wk", "call_id": call},
            args_hash="h",
            tool_class=ToolClass.READ,
            state=CallState.SUCCEEDED,
        )
        for i, call in enumerate(("w1a", "w1b"))
    ]
    reviewer = Session(
        session_id="ses_rev",
        owner="alice",
        created_at=T0,
        updated_at=T0,
        last_activity_at=T0,
        status=SessionStatus.RUNNING,
        limits=service.store.load(sid).session.limits,
        goal="g",
        plan=Plan(steps=[PlanStep(text="x")], accepted_at=T0),
        tool_calls=reads,
        team=TeamInfo(role="reviewer", lead_id=sid, label="Reviewer", packet=packet),
    )
    spec = service.loop._registry.get("submit_review")
    from backend.agent.tools import ToolContext

    ctx = ToolContext(session=reviewer, principal=None, services=None, team=service.team)
    verdict = {
        "agent_id": "wk",
        "claim_id": "c1",
        "verdict": "supported",
        "evidence_call_id": "w1a" if cited else "w1b",
    }
    if cited:  # cited by the claim: accepted
        assert spec.handler(ctx, spec.input_model(verdicts=[verdict])).data["verdicts"]
    else:  # in the packet and read, but not one of this claim's own calls
        with pytest.raises(ValidationError, match="cite"):
            spec.handler(ctx, spec.input_model(verdicts=[verdict]))


# ------------------------------------------------------------------ live bus and SSE slots


def test_live_bus_keeps_the_last_id_when_it_drops_an_idle_ring():
    """Should-fix 6."""
    from backend.agent.live import IDLE_DROP_SECONDS, LiveBus

    now = [0.0]
    bus = LiveBus(clock=lambda: now[0])
    for _ in range(3):
        bus.publish("a", {"type": "commit"})
    now[0] += IDLE_DROP_SECONDS + 1
    bus.publish("b", {"type": "commit"})  # drops the idle ring of "a"
    assert bus.last_id("a") == 3  # a client holding id 3 is not left ahead of a restarted count
    assert bus.publish("a", {"type": "commit"}) == 4


def test_the_sse_slot_is_taken_atomically_and_given_back_once():
    """Should-fix 7."""
    from backend.agent.live import LiveBus, SseFrames

    bus = LiveBus()
    taken: list[bool] = []
    barrier = threading.Barrier(12)

    def grab() -> None:
        barrier.wait()
        taken.append(bus.try_acquire_client(3))

    pool = [threading.Thread(target=grab) for _ in range(12)]
    for t in pool:
        t.start()
    for t in pool:
        t.join(10)
    assert sum(taken) == 3 and bus.clients == 3  # two requests cannot both pass the cap
    frames = SseFrames(bus, "s", 0)
    bus.release_client()
    frames.close()
    frames.close()  # given back once
    del frames
    assert bus.clients == 1  # 3 taken, one released by hand, one by close()
    unread = SseFrames(bus, "s", 0)
    del unread  # a client that left before the first frame still gives its slot back
    assert bus.clients == 0


def test_the_stream_cap_setting_is_at_most_sixteen():
    from tests.agent.test_service import _settings

    assert not [p for p in _settings(agent_stream_max_clients=16).problems() if "STREAM" in p]
    assert [p for p in _settings(agent_stream_max_clients=17).problems() if "STREAM" in p]


# ------------------------------------------------------------------ review end state, view


def test_a_reviewer_that_ends_without_verdicts_marks_the_review_failed():
    """Should-fix 10."""
    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    lead = service.store.load(sid).session
    worker = lead.team.children[0]
    with service.store.transaction(sid) as s:
        s.team.children.append("ses_reviewer")
    reviewer = service.store.load(worker).session.model_copy(deep=True)
    reviewer.session_id = "ses_reviewer"
    reviewer.team = reviewer.team.model_copy(update={"role": "reviewer", "verdicts": []})
    reviewer.status = SessionStatus.CANCELLED
    service.store.create(reviewer)
    service.team.on_run_end("ses_reviewer")
    state = service.store.load(sid).session.team
    assert state.review_state == "failed" and state.verdicts == []
    assert service.get_session(ALICE, sid).team.review.state == "failed"


def test_the_review_table_marks_claims_with_unverified_numbers_and_spend_reads_the_ledger():
    """Should-fix 11 and nit 12."""
    from backend.agent.view import build_team_view
    from ml_engine.contracts.agent import TeamClaim, TeamReport, TeamVerdict

    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    lead = service.store.load(sid).session
    worker = service.store.load(lead.team.children[0]).session
    worker.team.report = TeamReport(
        summary="s",
        claims=[TeamClaim(claim_id="c1", text="Recall is 0.77", unverified_numbers=["0.77"])],
    )
    lead.team.verdicts = [
        TeamVerdict(worker_id=worker.session_id, claim_id="c1", verdict="supported")
    ]
    view = build_team_view(lead, [worker], spend_usd=7.5)
    verdict = view.review.verdicts[0]
    assert verdict["unverified_numbers"] == ["0.77"] and verdict["label"] == "A"
    assert view.spend_usd == 7.5  # the ledger's number, not the largest member counter
    ledger = service.team.ledger_for(lead)
    ledger.spend = 3.25
    assert service.get_session(ALICE, sid).team.spend_usd == 3.25
