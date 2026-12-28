"""The shared team ledger: caps hold under threads, no deadlock, each cost counted once."""

from __future__ import annotations

import threading
from datetime import timedelta

from backend.agent.limits import LimitName, check_loop_top
from backend.agent.team import TeamLedger
from ml_engine.contracts.agent import (
    SessionCounters,
    SessionLimits,
    SessionStatus,
)
from tests.agent.team_support import ALICE, PLAN, T0, RecordingRunner, build_team, pending_card
from tests.support.scripted_converse import text_turn, tool_turn


def _limits(**kw) -> SessionLimits:
    base = {
        "max_converse_turns": 40,
        "max_tool_calls": 60,
        "max_costly_tool_calls": 100,
        "max_estimated_spend_usd": 10.0,
        "max_active_seconds": 7200,
        "max_repeated_identical_calls": 3,
    }
    return SessionLimits(**{**base, **kw})


def _hammer(ledger: TeamLedger, threads: int, per_thread: int, estimate: float) -> list[bool]:
    ok: list[bool] = []
    guard = threading.Lock()
    barrier = threading.Barrier(threads)

    def work(n: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            kind, _ = ledger.costly_verdict(
                f"agent-{n}", "train_stub", f"hash-{n}-{i}", estimate, commit=True
            )
            with guard:
                ok.append(kind == "ok")

    pool = [threading.Thread(target=work, args=(n,)) for n in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in pool)
    return ok


def test_spend_cap_is_never_passed_by_parallel_reservations():
    ledger = TeamLedger("lead", _limits(max_estimated_spend_usd=10.0), 2)
    ok = _hammer(ledger, threads=8, per_thread=10, estimate=1.0)
    assert sum(ok) == 10 and ledger.spend == 10.0 and ledger.costly == 10
    kind, name = ledger.costly_verdict("x", "train_stub", "one-more", 0.01, commit=True)
    assert (kind, name) == ("limit", LimitName.SPEND)


def test_costly_count_cap_is_never_passed_by_parallel_reservations():
    ledger = TeamLedger("lead", _limits(max_costly_tool_calls=7, max_estimated_spend_usd=1000), 2)
    ok = _hammer(ledger, threads=8, per_thread=10, estimate=0.5)
    assert sum(ok) == 7 and ledger.costly == 7


def test_unpriced_and_duplicate_calls_fail_closed():
    ledger = TeamLedger("lead", _limits(), 2)
    assert ledger.costly_verdict("a", "t", "h", None, commit=True) == ("not_priced", None)
    assert ledger.costly_verdict("a", "t", "h", 1.0, commit=True) == ("ok", None)
    assert ledger.costly_verdict("b", "t", "h", 1.0, commit=True) == ("duplicate", None)
    assert ledger.costly_verdict("a", "t", "h", 1.0, commit=False) == ("ok", None)  # same agent
    assert ledger.costly == 1 and ledger.spend == 1.0  # a check never charges


def test_sync_counts_each_change_once_and_mirrors_shared_fields():
    ledger = TeamLedger("lead", _limits(), 2)
    now = T0
    a, b = SessionCounters(), SessionCounters()
    a.converse_turns, a.tool_calls = 2, 3
    ledger.sync("a", a, now)
    ledger.sync("a", a, now)  # nothing new: nothing added
    b.converse_turns = 4
    ledger.sync("b", b, now)
    assert (ledger.turns, ledger.tool_calls) == (6, 3)
    ledger.costly_verdict("a", "t", "h", 3.0, commit=True)
    ledger.sync("b", b, now)
    assert b.estimated_spend_usd == 3.0 and b.costly_tool_calls == 1  # a mirror, not an addition
    ledger.sync("b", b, now)
    assert ledger.spend == 3.0 and ledger.costly == 1
    assert b.converse_turns == 4  # turn numbers stay the member's own


def test_team_clock_keeps_counting_while_the_lead_waits():
    ledger = TeamLedger("lead", _limits(max_active_seconds=7200), 2)
    ledger.open_span(T0)
    lead = SessionCounters()
    later = T0 + timedelta(hours=2, seconds=1)
    ledger.peek(lead, later)  # the lead was parked the whole time and accrued nothing
    assert lead.active_seconds > 7200
    assert check_loop_top(lead, ledger.limits).name is LimitName.ACTIVE
    ledger.close_span(later)
    worker = SessionCounters()
    worker.active_seconds = 50.0
    ledger.sync("w", worker, later)  # a closed span lets a member's own time count again
    assert ledger.active_closed > 7200 + 49


def test_turn_cap_is_team_wide():
    ledger = TeamLedger("lead", _limits(max_converse_turns=5), 2)
    for name in ("a", "b"):
        c = SessionCounters()
        c.converse_turns = 3
        ledger.sync(name, c, T0)
    stop = ledger.stop()
    assert stop is not None and stop.name is LimitName.TURNS and stop.current == 6


def test_child_and_lead_locks_never_deadlock():
    """child lock -> ledger lock only; a lead transaction may read a child without a lock."""
    runner = RecordingRunner()
    service, *_ = build_team(
        lead_steps=[tool_turn(PLAN, ("tu-sw", "start_workers", {"workers": _two()}))],
        runner=runner,
    )
    runner.bind(service.loop)
    sid = service.create_session(ALICE, "g").session_id
    service.loop.run(sid, "h")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h")
    store, team = service.store, service.team
    lead = store.load(sid).session
    child_id = lead.team.children[0]
    errors: list[BaseException] = []

    def child_side() -> None:
        try:
            for _ in range(60):
                with store.transaction(child_id) as c:
                    team.sync(c)
                    team.reserve(c, "train_stub", "h-child", 0.0001)
                team.on_run_end(child_id)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def lead_side() -> None:
        try:
            for _ in range(60):
                with store.transaction(sid) as ls:
                    team.sync(ls)
                    store.load(child_id)  # reading a child under the lead lock takes no lock
                    team.final_gate(ls)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    pool = [threading.Thread(target=child_side), threading.Thread(target=lead_side)]
    for t in pool:
        t.start()
    for t in pool:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in pool), "deadlock between the lead and a child lock"
    assert not errors


def _two() -> list[dict]:
    return [{"label": "A", "brief": "x"}, {"label": "B", "brief": "y"}]


def test_a_costly_call_is_counted_once_in_the_team_and_needs_a_card_in_autopilot():
    runner = RecordingRunner()
    lead_steps = [tool_turn(PLAN, ("tu-sw", "start_workers", {"workers": _two()}))]
    fakes_steps = [tool_turn(("c1", "train_stub", {})), text_turn("The step ran.")]
    service, _, _, _, _ = build_team(lead_steps=lead_steps, runner=runner, estimate_usd=2.5)
    runner.bind(service.loop)
    from backend.agent.team import ConverseClientPool
    from tests.agent.team_support import CLAUDE
    from tests.support.scripted_converse import ScriptedFakeConverseClient, ScriptStep

    worker = ScriptedFakeConverseClient(steps=[ScriptStep(t) for t in fakes_steps], model_id=CLAUDE)
    service.loop.clients = ConverseClientPool(service.loop._converse, lambda mid: worker)
    sid = service.create_session(
        ALICE, "g", mode="autopilot", autopilot_max_spend_usd=9.0
    ).session_id
    service.loop.run(sid, "h")
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h")
    child_id = service.store.load(sid).session.team.children[0]
    service.loop.run(child_id, "hc")
    child = service.store.load(child_id).session
    # The worker's paid step waits for a card although the lead is in Autopilot.
    assert child.status is SessionStatus.WAITING_FOR_APPROVAL
    approval = child.approvals[0]
    assert approval.tool == "train_stub" and approval.estimate_usd == 2.5
    service.decide_approval(
        ALICE,
        sid,
        approval.approval_id,
        "approve",
        args_hash=approval.args_hash,
        agent_id=child_id,
    )
    service.loop.run(child_id, "hc")
    ledger = service.team.ledger_for(service.store.load(sid).session)
    assert (ledger.costly, ledger.spend) == (1, 2.5)  # once, not once per counter
    done = service.store.load(child_id).session
    assert done.counters.costly_tool_calls == 1 and done.counters.estimated_spend_usd == 2.5
    # The ledger was written to S3 at the reservation, so a restart keeps the spend.
    assert service.store.get_team_ledger(sid)["spend"] == 2.5
