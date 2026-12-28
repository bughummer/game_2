"""Cancel of a live team: nothing may keep running, loop, merge or start after the owner cancels.

Every test is offline. ``QueueRunner`` records kicks and runs them only when a test calls
``_pump``, so a member can be held "running" (kicked, not yet stepping) at the moment of the
cancel, and a runaway kick chain fails the test instead of looping forever.
"""

from __future__ import annotations

import functools
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from backend.agent.store import SessionLoadError
from backend.errors import ConflictError
from ml_engine.contracts.agent import ApprovalStatus, AwaitedJob, CallState, SessionStatus
from tests.agent.team_support import (
    ALICE,
    CLAUDE,
    NOVA,
    PLAN,
    RecordingRunner,
    build_team,
    pending_card,
)
from tests.agent.test_team_critic import DEFAULT, DualFake, _worker
from tests.support.scripted_converse import text_turn, tool_turn

CANCELLED = SessionStatus.CANCELLED
GOAL_PLAN = {
    "goal": "Compare two model families on churn.",
    "leakage": "Drop id columns and run the leakage screen first.",
    "split": "Stratified 80/20 split, fixed seed.",
    "metric": "AUC, because the classes are imbalanced.",
    "baseline": "A majority-class dummy model.",
    "comparison": "Same data, split and feature set for both workers.",
}
_MAX_PUMPED_RUNS = 60


class QueueRunner(RecordingRunner):
    """Records kicks like ``RecordingRunner`` and keeps the ones not run yet."""

    def __init__(self) -> None:
        super().__init__()
        self.pending: list[str] = []

    def kick(self, session_id: str) -> None:
        super().kick(session_id)
        self.pending.append(session_id)


class FakeOrchestrator:
    def __init__(self, fail_on: str | None = None) -> None:
        self.stopped: list[str] = []
        self.fail_on = fail_on

    def stop(self, execution_id: str) -> None:
        if execution_id == self.fail_on:
            raise RuntimeError("SageMaker said no")
        self.stopped.append(execution_id)


class FakeAnalysis:
    """Every awaited job has ended successfully."""

    def execution_status(self, experiment_id, execution_id=None):
        return SimpleNamespace(status="SUCCEEDED", jobs=[], failure_message=None, failure_code=None)


def _workers(n: int) -> list[dict[str, str]]:
    return [{"label": chr(65 + i), "brief": f"task {i}"} for i in range(n)]


def _make(n: int = 2, *, start_args: dict | None = None, **kw: Any) -> SimpleNamespace:
    """A team-enabled lead (Claude/Nova workers, one default-model fake for the checkers)."""
    runner = QueueRunner()
    critic = kw.pop("agent_team_critic", False)
    args = start_args or {"workers": _workers(n)}
    lead_steps = [
        tool_turn(PLAN, ("tu-sw", "start_workers", args), text="Plan."),
        tool_turn(("tu-gr", "get_worker_reports", {})),
        text_turn("The AUC is 0.91."),
        text_turn("Final: the AUC is 0.91."),
        text_turn("Final: the AUC is 0.91 (second)."),
    ]
    claim = [{"text": "AUC is 0.91", "call_ids": ["w1a"]}]
    claude = _worker("w1", claim)
    if n > 2:
        claude += _worker("w3", [{"text": "AUC is 0.91", "call_ids": ["w3a"]}])
    fake = DualFake()
    service, _, lead, clients, _ = build_team(
        lead_steps=lead_steps,
        fakes={
            CLAUDE: claude,
            NOVA: _worker("w2", [{"text": "AUC is 0.91", "call_ids": ["w2a"]}]),
            DEFAULT: fake,
        },
        runner=runner,
        agent_model_id=DEFAULT,
        agent_team_critic=critic,
        **kw,
    )
    runner.bind(service.loop)
    sid = service.create_session(ALICE, "compare").session_id
    return SimpleNamespace(
        service=service, sid=sid, runner=runner, lead=lead, clients=clients, dual=fake
    )


def _role(service, session_id: str) -> str:
    team = service.store.load(session_id).session.team
    return team.role if team is not None else "lead"


def _pump(rig, hold: tuple[str, ...] = ()) -> None:
    """Run kicked sessions first-in-first-out, like the inline runner, except held roles."""
    runs = 0
    while True:
        index = next(
            (i for i, s in enumerate(rig.runner.pending) if _role(rig.service, s) not in hold),
            None,
        )
        if index is None:
            return
        runs += 1
        assert runs <= _MAX_PUMPED_RUNS, "the kicks never stop: something keeps restarting"
        rig.service.loop.run(rig.runner.pending.pop(index), "h")


def _approve(rig, tool: str) -> None:
    card = pending_card(rig.service, ALICE, rig.sid)
    assert card.tool == tool
    rig.service.decide_approval(
        ALICE, rig.sid, card.approval_id, "approve", args_hash=card.args_hash
    )


def _kids(rig) -> list[str]:
    return list(rig.service.store.load(rig.sid).session.team.children)


def _status(rig, session_id: str) -> SessionStatus:
    return rig.service.store.load(session_id).session.status


def _lead(rig):
    return rig.service.store.load(rig.sid).session


def _turns(rig) -> int:
    """Model requests made by every fake so far (lead, workers, reviewer, critic)."""
    total = len(rig.lead.requests)
    for client in rig.clients.values():
        total += len(getattr(client, "requests", []))
        reviewer = getattr(client, "reviewer", None)
        total += len(reviewer.requests) if reviewer is not None else 0
    return total


def _to_workers(rig) -> list[str]:
    """Lead approved and ran ``start_workers``; the members are kicked but have not run."""
    _pump(rig)
    _approve(rig, "start_workers")
    _pump(rig, hold=("worker",))
    return _kids(rig)


def _to_reviewer(rig) -> str:
    """Workers done, review approved; the reviewer is kicked and held."""
    _to_workers(rig)
    _pump(rig)
    assert _lead(rig).status is SessionStatus.WAITING_FOR_USER
    rig.service.resume(ALICE, rig.sid)
    _pump(rig)
    _approve(rig, "start_review")
    _pump(rig, hold=("reviewer",))
    (reviewer,) = [k for k in _kids(rig) if _role(rig.service, k) == "reviewer"]
    return reviewer


def _to_critic(rig) -> str:
    """Review done, critic approved; the critic is kicked and held."""
    _to_reviewer(rig)
    _pump(rig)
    rig.service.resume(ALICE, rig.sid)
    _pump(rig)
    _approve(rig, "start_critic")
    _pump(rig, hold=("critic",))
    (critic,) = [k for k in _kids(rig) if _role(rig.service, k) == "critic"]
    return critic


def _before_tool(rig, tool: str, action) -> None:
    """Run ``action`` once, just before the executor runs ``tool`` (the call is ``executing``)."""
    executor = rig.service.loop._executor
    real = executor.execute
    done: list[bool] = []

    @functools.wraps(real)
    def execute(snapshot, spec, *args, **kwargs):
        if spec.name == tool and not done:
            done.append(True)
            action()
        return real(snapshot, spec, *args, **kwargs)

    executor.execute = execute


def _job(execution_id: str, state: str = "running") -> AwaitedJob:
    return AwaitedJob(
        execution_id=execution_id,
        experiment_id="exp_1",
        tool_call_id="c1",
        kind="training",
        state=state,  # type: ignore[arg-type]
    )


# ------------------------------------------------------------------ 1. cancel the lead


def test_cancel_lead_with_running_and_queued_workers_stops_everything():
    rig = _make(3)
    kids = _to_workers(rig)
    service = rig.service
    assert len(kids) == 3
    ledger = service.team.ledger_for(_lead(rig))
    assert sorted(ledger.states.values()).count("queued") == 1  # max 2 active, one waits
    orchestrator = FakeOrchestrator()
    service._orchestrator = orchestrator
    for owner, job in ((rig.sid, "x-lead"), (kids[0], "x-w0"), (kids[2], "x-queued")):
        with service.store.transaction(owner) as s:
            s.awaited_jobs.append(_job(job))
    turns, kicks = _turns(rig), list(rig.runner.kicked)

    view = service.cancel(ALICE, rig.sid)

    assert view.status is CANCELLED
    assert [_status(rig, k) for k in kids] == [CANCELLED] * 3
    assert sorted(orchestrator.stopped) == ["x-lead", "x-queued", "x-w0"]
    assert rig.runner.kicked == kicks  # a cancel starts nothing
    _pump(rig)  # whatever was already kicked now runs
    for kid in kids:
        service.loop.run(kid, "h")  # a runner that picks a member up late
    service.loop.run(rig.sid, "h")
    assert _turns(rig) == turns, "a model turn happened after the cancel"
    assert _lead(rig).status is CANCELLED
    assert [_status(rig, k) for k in kids] == [CANCELLED] * 3
    assert not rig.runner.pending


def test_cancel_lead_rejects_member_approvals_and_cancels_pending_calls():
    rig = _make(2)
    rig.clients[CLAUDE].steps = [  # worker A asks for a costly call, which needs a card
        type(rig.clients[CLAUDE].steps[0])(tool_turn(("t1", "train_stub", {"tag": "x"})))
    ]
    kids = _to_workers(rig)
    service = rig.service
    _pump(rig)
    worker_a = next(k for k in kids if service.store.load(k).session.team.model_id == CLAUDE)
    before = service.store.load(worker_a).session
    assert before.status is SessionStatus.WAITING_FOR_APPROVAL
    assert [a.status for a in before.approvals] == [ApprovalStatus.PENDING]
    turns = _turns(rig)

    service.cancel(ALICE, rig.sid)

    after = service.store.load(worker_a).session
    assert after.status is CANCELLED
    assert [a.status for a in after.approvals] == [ApprovalStatus.REJECTED]
    call = next(r for r in after.tool_calls if r.tool == "train_stub")
    assert call.state is CallState.CANCELLED and not after.pending_tool_use_ids
    service.loop.run(worker_a, "h")
    assert _turns(rig) == turns


# ------------------------------------------------------------------ 2. checkers


def test_cancel_with_a_reviewer_running_never_lets_it_step_or_merge():
    rig = _make(2)
    reviewer = _to_reviewer(rig)
    turns = _turns(rig)
    assert _status(rig, reviewer) is SessionStatus.RUNNING

    rig.service.cancel(ALICE, rig.sid)
    _pump(rig)
    rig.service.loop.run(reviewer, "h")

    assert _status(rig, reviewer) is CANCELLED and _lead(rig).status is CANCELLED
    assert _turns(rig) == turns
    lead = _lead(rig)
    assert lead.team.verdicts == []
    assert not any(
        e.kind == "tool_call" and e.data.get("by") == "engine" for e in lead.transcript[-1:]
    )


def test_a_reviewer_verdict_that_lands_after_the_cancel_is_not_merged_into_the_lead():
    rig = _make(2)
    reviewer = _to_reviewer(rig)
    _before_tool(rig, "submit_review", lambda: rig.service.cancel(ALICE, rig.sid))

    _pump(rig)

    assert _lead(rig).status is CANCELLED and _status(rig, reviewer) is CANCELLED
    assert _lead(rig).team.verdicts == []
    assert _lead(rig).team.review_state != "done"


def test_a_critique_that_lands_after_the_cancel_is_not_merged_or_delivered():
    rig = _make(2, agent_team_critic=True)
    critic = _to_critic(rig)
    marks = len(_lead(rig).transcript)
    _before_tool(rig, "submit_critique", lambda: rig.service.cancel(ALICE, rig.sid))

    _pump(rig)

    lead = _lead(rig)
    assert lead.status is CANCELLED and _status(rig, critic) is CANCELLED
    assert lead.team.critique is None and lead.team.critic_state != "done"
    assert not any(e.data.get("kind") == "critic" for e in lead.transcript[marks:])
    assert not rig.runner.pending


def test_cancel_with_a_critic_running_never_lets_it_step():
    rig = _make(2, agent_team_critic=True)
    critic = _to_critic(rig)
    turns = _turns(rig)

    rig.service.cancel(ALICE, rig.sid)
    _pump(rig)
    rig.service.loop.run(critic, "h")

    assert _status(rig, critic) is CANCELLED and _turns(rig) == turns
    assert _lead(rig).team.critique is None


def test_cancel_with_a_plan_critic_running_starts_no_worker_and_merges_nothing():
    rig = _make(
        2,
        start_args={"workers": _workers(2), "plan": GOAL_PLAN},
        agent_team_critic=True,
        agent_team_plan_critic=True,
    )
    _pump(rig, hold=("critic",))
    lead = _lead(rig)
    plan_critic = lead.team.plan_critic_id
    assert plan_critic and _status(rig, plan_critic) is SessionStatus.RUNNING
    turns = _turns(rig)

    rig.service.cancel(ALICE, rig.sid)
    _pump(rig)
    rig.service.loop.run(plan_critic, "h")

    lead = _lead(rig)
    assert lead.status is CANCELLED and _status(rig, plan_critic) is CANCELLED
    assert lead.team.children == [plan_critic]  # no worker was ever started
    assert lead.team.plan_critique is None and lead.team.plan_critic_state != "done"
    assert _turns(rig) == turns and not rig.runner.pending
    assert (
        next(r for r in lead.tool_calls if r.tool == "start_workers").state is CallState.CANCELLED
    )


# ------------------------------------------------------------------ 3. cancel one worker


def test_cancelling_one_worker_parks_the_lead_and_no_new_worker_can_start():
    rig = _make(2)
    kids = _to_workers(rig)
    service = rig.service

    service.cancel(ALICE, kids[0])  # a member can be cancelled alone
    assert _status(rig, kids[0]) is CANCELLED and _status(rig, rig.sid) is not CANCELLED
    assert _status(rig, kids[1]) is SessionStatus.RUNNING  # its sibling is untouched
    _pump(rig)

    lead = _lead(rig)
    assert lead.status is SessionStatus.WAITING_FOR_USER and lead.team.wake_pending
    assert "A cancelled" in " ".join(e.text or "" for e in lead.transcript[-3:])
    with pytest.raises(ConflictError):  # a cancelled member is final
        service.resume(ALICE, rig.sid, agent_id=kids[0])
    # The lead keeps working with what is left, but it can never start a second team:
    # the cancelled worker still counts as a member, so team_exists applies (limits hold too).
    with pytest.raises(ConflictError, match="already has a team"):
        service.team.plan_workers(lead, [("C", "t", None), ("D", "t", None)])
    service.resume(ALICE, rig.sid)
    _pump(rig)
    assert pending_card(service, ALICE, rig.sid).tool == "start_review"  # not start_workers
    assert [r.state for r in _lead(rig).tool_calls if r.tool == "start_workers"] == [
        CallState.SUCCEEDED
    ]


# ------------------------------------------------------------------ 4. a member cancel fails


def _flaky_cancel(service, bad: str, monkeypatch):
    real = service._apply_cancel

    def apply_cancel(s, user, **kw):
        if s.session_id == bad:
            raise RuntimeError("store down")
        return real(s, user, **kw)

    monkeypatch.setattr(service, "_apply_cancel", apply_cancel)
    return real


def test_a_member_whose_cancel_raises_leaves_the_lead_cancelled_and_only_a_log_line(
    monkeypatch, caplog
):
    rig = _make(3)
    kids = _to_workers(rig)
    _flaky_cancel(rig.service, kids[1], monkeypatch)

    with caplog.at_level(logging.ERROR):
        view = rig.service.cancel(ALICE, rig.sid)

    assert view.status is CANCELLED
    assert [_status(rig, k) for k in kids] == [CANCELLED, SessionStatus.RUNNING, CANCELLED]
    assert any("could not be cancelled" in r.getMessage() for r in caplog.records)
    # Nothing in the returned view tells the owner that a member is still running.
    assert [lane.status for lane in view.team.lanes if lane.agent_id == kids[1]] == ["running"]


def test_a_second_cancel_retries_the_member_that_could_not_be_cancelled(monkeypatch):
    rig = _make(2)
    kids = _to_workers(rig)
    undo = _flaky_cancel(rig.service, kids[0], monkeypatch)
    rig.service.cancel(ALICE, rig.sid)
    assert _status(rig, kids[0]) is SessionStatus.RUNNING
    monkeypatch.setattr(rig.service, "_apply_cancel", undo)

    rig.service.cancel(ALICE, rig.sid)

    assert [_status(rig, k) for k in kids] == [CANCELLED, CANCELLED]


def test_a_member_left_running_after_a_failed_cancel_does_not_step(monkeypatch):
    rig = _make(2)
    kids = _to_workers(rig)
    _flaky_cancel(rig.service, kids[0], monkeypatch)
    rig.service.cancel(ALICE, rig.sid)
    turns = _turns(rig)

    rig.service.loop.run(kids[0], "h")

    assert _turns(rig) == turns


def _set_lead_status(rig, status: SessionStatus) -> None:
    with rig.service.store.transaction(rig.sid) as lead:
        lead.status = status


def test_a_member_of_a_live_lead_still_steps():
    rig = _make(2)
    kids = _to_workers(rig)
    turns = _turns(rig)

    rig.service.loop.run(kids[0], "h")

    assert _turns(rig) > turns
    assert _status(rig, kids[0]) is not CANCELLED


def test_a_member_stops_without_a_model_turn_when_the_lead_is_cancelled_mid_run():
    rig = _make(2)
    kids = _to_workers(rig)
    loop = rig.service.loop
    loop.step(kids[0])  # one model turn while the lead is live
    assert _status(rig, kids[0]) is SessionStatus.RUNNING
    _set_lead_status(rig, CANCELLED)  # the lead's cancel reached the lead only
    turns = _turns(rig)

    assert loop.step(kids[0]).name == "DONE"

    assert _turns(rig) == turns
    assert _status(rig, kids[0]) is CANCELLED
    loop.run(kids[0], "h")  # a later kick does nothing either
    assert _turns(rig) == turns


@pytest.mark.parametrize("status", [SessionStatus.FAILED, SessionStatus.COMPLETED])
def test_a_lead_that_failed_or_completed_is_not_treated_as_a_cancel(status):
    rig = _make(2)
    kids = _to_workers(rig)
    _set_lead_status(rig, status)
    turns = _turns(rig)

    rig.service.loop.run(kids[0], "h")

    assert _turns(rig) > turns
    assert _status(rig, kids[0]) is not CANCELLED


def test_a_session_outside_a_team_is_untouched_by_the_lead_check():
    rig = _make(2)
    plain = rig.service.create_session(ALICE, "plain").session_id
    assert rig.service.store.load(plain).session.team is None

    assert rig.service.loop._member_of_cancelled_lead(plain) is False
    assert rig.service.loop._member_of_cancelled_lead(rig.sid) is False  # the lead itself
    assert _status(rig, plain) is SessionStatus.RUNNING


# ------------------------------------------------------------------ 5. a call is executing


def test_a_call_executing_at_cancel_lands_its_result_and_nothing_new_starts():
    rig = _make(2)
    lead_steps = [
        tool_turn(
            PLAN, ("c1", "get_number", {"name": "auc"}), ("c2", "get_number", {"name": "f1"})
        ),
        text_turn("never asked for"),
    ]
    rig.lead.steps = [type(rig.lead.steps[0])(t) for t in lead_steps]
    _before_tool(rig, "get_number", lambda: rig.service.cancel(ALICE, rig.sid))

    _pump(rig)

    lead = _lead(rig)
    assert lead.status is CANCELLED
    states = {r.tool_call_id: r.state for r in lead.tool_calls}
    assert states["c1"] is CallState.SUCCEEDED  # the executing call's result landed
    assert states["c2"] is CallState.CANCELLED  # the queued call never ran
    assert not lead.pending_tool_use_ids
    assert len(rig.lead.requests) == 1  # no model turn after the cancel
    assert not rig.runner.pending


@pytest.mark.parametrize("tool", ["start_workers"])
def test_a_spawn_that_runs_after_the_cancel_starts_no_member(tool):
    """Cancel arrives while ``start_workers`` is executing: members must not appear afterwards."""
    rig = _make(2)
    _pump(rig)
    _approve(rig, tool)
    _before_tool(rig, tool, lambda: rig.service.cancel(ALICE, rig.sid))

    _pump(rig, hold=("worker",))

    lead = _lead(rig)
    kids = lead.team.children if lead.team else []
    assert lead.status is CANCELLED
    assert all(_status(rig, k) is CANCELLED for k in kids), "a member runs for a cancelled lead"
    assert not [s for s in rig.runner.pending if _status(rig, s) is SessionStatus.RUNNING]


def test_a_reviewer_spawned_after_the_cancel_does_not_run():
    rig = _make(2)
    _to_workers(rig)
    _pump(rig)
    rig.service.resume(ALICE, rig.sid)
    _pump(rig)
    _approve(rig, "start_review")
    _before_tool(rig, "start_review", lambda: rig.service.cancel(ALICE, rig.sid))
    turns = _turns(rig)

    _pump(rig)

    assert _lead(rig).status is CANCELLED
    assert not [k for k in _kids(rig) if _status(rig, k) is SessionStatus.RUNNING]
    assert not [k for k in _kids(rig) if _role(rig.service, k) == "reviewer"] or all(
        _status(rig, k) is CANCELLED for k in _kids(rig) if _role(rig.service, k) == "reviewer"
    )
    assert _lead(rig).team.review_state == "none"
    assert _turns(rig) == turns


# ------------------------------------------------------------------ 6. auto wake and watcher


def test_auto_wake_never_resumes_a_cancelled_lead_when_members_end_afterwards():
    rig = _make(2, agent_team_auto_wake=True)
    kids = _to_workers(rig)
    rig.service.cancel(ALICE, rig.sid)
    turns, kicks = _turns(rig), len(rig.runner.kicked)

    for kid in kids:  # each member's run ends: this is where the wake would come from
        rig.service.loop.run(kid, "h")
    rig.service.team._maybe_wake(rig.sid, rig.service.team.ledger_for(_lead(rig)))
    _pump(rig)

    assert _lead(rig).status is CANCELLED and not _lead(rig).team.wake_pending
    assert rig.sid not in rig.runner.kicked[kicks:]
    assert _turns(rig) == turns


def test_auto_wake_that_already_kicked_the_lead_does_not_step_it_after_the_cancel():
    rig = _make(2, agent_team_auto_wake=True)
    _to_workers(rig)
    _pump(rig, hold=("lead",))  # the workers finish; auto wake sets the lead running and kicks it
    assert _lead(rig).status is SessionStatus.RUNNING and rig.sid in rig.runner.pending
    turns = _turns(rig)

    rig.service.cancel(ALICE, rig.sid)
    _pump(rig)

    assert _lead(rig).status is CANCELLED and _turns(rig) == turns


def test_a_job_that_ends_after_the_cancel_does_not_wake_or_change_the_lead():
    rig = _make(2, agent_team_auto_wake=True)
    _to_workers(rig)
    service = rig.service
    with service.store.transaction(rig.sid) as s:
        s.awaited_jobs.append(_job("x-lead"))
    service.watcher._analysis = FakeAnalysis()
    service.watcher.register(rig.sid)
    service.cancel(ALICE, rig.sid, stop_jobs=False)  # the job keeps running; it ends later
    kicks, turns = list(rig.runner.kicked), _turns(rig)
    revision = _lead(rig).revision

    assert service.watcher.sweep_jobs() == 0
    _pump(rig)

    assert rig.sid not in service.watcher.active
    assert _lead(rig).status is CANCELLED and _lead(rig).revision == revision
    assert _lead(rig).awaited_jobs[0].state == "running"  # the watcher did not touch it
    assert rig.runner.kicked == kicks and _turns(rig) == turns


# ------------------------------------------------------------------ 7. twice, with a card


def test_cancel_twice_is_idempotent():
    rig = _make(2)
    kids = _to_workers(rig)
    orchestrator = FakeOrchestrator()
    rig.service._orchestrator = orchestrator
    with rig.service.store.transaction(kids[0]) as s:
        s.awaited_jobs.append(_job("x-w0"))

    kicks = list(rig.runner.kicked)
    first = rig.service.cancel(ALICE, rig.sid)
    revision = _lead(rig).revision
    second = rig.service.cancel(ALICE, rig.sid)

    assert first.status is second.status is CANCELLED
    assert _lead(rig).revision == revision
    assert orchestrator.stopped == ["x-w0"]  # stopped once, not twice
    assert rig.runner.kicked == kicks


def test_cancel_with_the_worker_card_pending_starts_no_member_and_the_card_is_dead():
    rig = _make(2)
    _pump(rig)
    card = pending_card(rig.service, ALICE, rig.sid)
    assert card.tool == "start_workers"

    rig.service.cancel(ALICE, rig.sid)
    rig.service.cancel(ALICE, rig.sid)

    lead = _lead(rig)
    assert lead.status is CANCELLED and not lead.team and not rig.runner.pending
    assert [a.status for a in lead.approvals] == [ApprovalStatus.REJECTED]
    with pytest.raises(ConflictError, match="cannot be decided again"):
        rig.service.decide_approval(
            ALICE, rig.sid, card.approval_id, "approve", args_hash=card.args_hash
        )
    _pump(rig)
    assert not _lead(rig).team and not rig.runner.pending


def test_cancel_with_the_plan_critic_hold_card_pending_starts_no_worker():
    rig = _make(
        2,
        start_args={"workers": _workers(2), "plan": GOAL_PLAN},
        agent_team_critic=True,
        agent_team_plan_critic=True,
    )
    _pump(rig)  # plan critic runs; its concern holds the worker card
    card = pending_card(rig.service, ALICE, rig.sid)
    assert card.tool == "start_workers"
    kids_before = _kids(rig)

    rig.service.cancel(ALICE, rig.sid)
    rig.service.cancel(ALICE, rig.sid)

    lead = _lead(rig)
    assert lead.status is CANCELLED and lead.team.children == kids_before
    assert all(
        _status(rig, k) is CANCELLED or _status(rig, k) is SessionStatus.COMPLETED
        for k in kids_before
    )
    assert all(a.status is ApprovalStatus.REJECTED for a in lead.approvals)
    with pytest.raises(ConflictError):
        rig.service.decide_approval(
            ALICE, rig.sid, card.approval_id, "approve", args_hash=card.args_hash
        )
    assert not rig.service.team.has_workers(lead) and not rig.runner.pending


# ------------------------------------------------------------------ 8. nothing after cancel


def test_steer_continue_resume_and_decide_are_refused_after_cancel():
    rig = _make(2)
    kids = _to_workers(rig)
    service = rig.service
    service.cancel(ALICE, rig.sid)
    kicks, revision = list(rig.runner.kicked), _lead(rig).revision

    for target in (rig.sid, kids[0]):  # the lead, and a member
        with pytest.raises(ConflictError):
            service.send_message(ALICE, target, "keep going")  # steer
        with pytest.raises(ConflictError):
            service.resume(ALICE, rig.sid, agent_id=None if target == rig.sid else target)
        with pytest.raises(ConflictError):
            service.continue_after_limit(
                ALICE,
                rig.sid,
                "max_converse_turns",
                5,
                agent_id=None if target == rig.sid else target,
            )

    assert rig.runner.kicked == kicks and _lead(rig).revision == revision
    assert _status(rig, rig.sid) is CANCELLED
    assert [_status(rig, k) for k in kids] == [CANCELLED] * 2


# ------------------------------------------------------------------ 6. member stopped by the loop: jobs


def _member_with_job(rig, kid: str, orchestrator: FakeOrchestrator) -> list[Any]:
    """Give the member a running job; return the list that collects loop-side job audits."""
    expiry = rig.service.loop._expiry
    expiry._orchestrator = orchestrator
    audits: list[Any] = []
    real = expiry._write_audit
    expiry._write_audit = lambda s, rec: (audits.append(rec), real(s, rec))[1]
    with rig.service.store.transaction(kid) as s:
        s.awaited_jobs.append(_job("x-member"))
    return audits


def test_a_member_stopped_by_the_loop_check_stops_its_jobs_once_and_frees_its_slot():
    rig = _make(2)
    kids = _to_workers(rig)
    orchestrator = FakeOrchestrator()
    audits = _member_with_job(rig, kids[0], orchestrator)
    _set_lead_status(rig, CANCELLED)  # the lead's cancel never reached this member

    rig.service.loop.run(kids[0], "h")

    assert _status(rig, kids[0]) is CANCELLED
    assert orchestrator.stopped == ["x-member"]
    assert [(r.event_type, r.result_status) for r in audits] == [("job_stopped", "success")]
    assert rig.service.store.load(kids[0]).session.lease is None
    assert rig.service.team.ledger_for(_lead(rig)).states[kids[0]] == "done"

    # A second lead cancel skips the CANCELLED member: no second stop, no second audit.
    rig.service.cancel(ALICE, rig.sid)
    rig.service.loop.run(kids[0], "h")
    assert orchestrator.stopped == ["x-member"]
    assert len(audits) == 1


def test_a_failed_job_stop_in_the_loop_check_is_audited_and_the_member_is_still_cancelled():
    rig = _make(2)
    kids = _to_workers(rig)
    audits = _member_with_job(rig, kids[0], FakeOrchestrator(fail_on="x-member"))
    _set_lead_status(rig, CANCELLED)

    rig.service.loop.run(kids[0], "h")  # must not raise

    assert _status(rig, kids[0]) is CANCELLED
    assert [(r.event_type, r.result_status) for r in audits] == [("job_stopped", "failure")]


def test_a_member_whose_lead_record_is_missing_keeps_running_without_a_crash(monkeypatch):
    rig = _make(2)
    kids = _to_workers(rig)
    orchestrator = FakeOrchestrator()
    _member_with_job(rig, kids[0], orchestrator)
    store = rig.service.loop._store
    real = store.load

    def load(session_id, *a, **kw):
        if session_id == rig.sid:
            raise SessionLoadError(session_id, "not_found", "no such session")
        return real(session_id, *a, **kw)

    monkeypatch.setattr(store, "load", load)

    assert rig.service.loop._member_of_cancelled_lead(kids[0]) is False

    monkeypatch.undo()
    assert _status(rig, kids[0]) is SessionStatus.RUNNING
    assert orchestrator.stopped == []
