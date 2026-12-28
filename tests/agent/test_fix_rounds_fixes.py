"""Fixes from docs/fix_rounds_review.md (S-1 to S-5, N-2 to N-4)."""

from __future__ import annotations

import pytest

from backend.agent import critic as critic_mod
from backend.agent.live import LiveBus, SseFrames
from backend.agent.store import SessionPersistError
from backend.errors import NotFoundError
from ml_engine.contracts.agent import AwaitedJob, SessionStatus
from tests.agent.team_support import ALICE
from tests.agent.test_team_approvals import BOB
from tests.agent.test_team_review_fixes import _lead_with_card


def _wait_on_team(job: str | None = None):
    """A lead parked in ``waiting_for_job`` while its workers have not finished."""
    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    lead = service.store.load(sid).session
    assert lead.status is SessionStatus.WAITING_FOR_JOB
    if job:
        with service.store.transaction(sid) as s:
            s.awaited_jobs.append(
                AwaitedJob(
                    execution_id="x1",
                    experiment_id="exp_1",
                    tool_call_id="c1",
                    kind="training",
                    state=job,  # type: ignore[arg-type]
                )
            )
    return service, sid, lead.team.children


def _end_members(service, kids):
    for kid in kids:
        with service.store.transaction(kid) as child:
            child.status = SessionStatus.FAILED
        service.team.on_run_end(kid)


# ------------------------------------------------------------------ S-1
def test_a_worker_ending_does_not_settle_a_wait_for_a_real_job():
    service, sid, kids = _wait_on_team("running")
    _end_members(service, kids)
    lead = service.store.load(sid).session
    assert lead.status is SessionStatus.WAITING_FOR_JOB
    assert not lead.team.wake_pending


def test_a_lead_waiting_on_the_team_is_still_settled_when_the_last_worker_ends():
    service, sid, kids = _wait_on_team()
    _end_members(service, kids)
    lead = service.store.load(sid).session
    assert lead.status is SessionStatus.WAITING_FOR_USER and lead.team.wake_pending


def test_a_lead_waiting_on_both_settles_only_once_the_job_has_ended():
    service, sid, kids = _wait_on_team("running")
    _end_members(service, kids)
    assert service.store.load(sid).session.status is SessionStatus.WAITING_FOR_JOB
    with service.store.transaction(sid) as s:
        s.awaited_jobs[0].state = "succeeded"
    lead = service.store.load(sid).session
    service.team._maybe_wake(sid, service.team.ledger_for(lead))
    assert service.store.load(sid).session.status is SessionStatus.WAITING_FOR_USER


# ------------------------------------------------------------------ S-3
class _BrokenClose:
    def __next__(self):
        raise StopIteration

    def close(self):
        raise RuntimeError("close failed")


def test_the_sse_slot_is_given_back_once_even_if_the_generator_close_raises():
    bus = LiveBus()
    assert bus.try_acquire_client(4)
    frames = SseFrames(bus, "s1", 0)
    frames._frames = _BrokenClose()  # type: ignore[assignment]
    with pytest.raises(RuntimeError):
        frames.close()
    assert bus.clients == 0
    frames.close()  # a second close (or __del__) does not release a slot that is not ours
    assert bus.clients == 0


# ------------------------------------------------------------------ S-4, S-5, N-3
def _facts(tool: str, data: dict, item: str):
    return critic_mod.EXTRACTORS[item][tool](data)


def test_validation_labels_present_none_is_unknown_not_no_labels():
    trimmed = _facts("get_validation", {"status": "completed", "report": {}}, "split")
    assert trimmed == {"validation_completed": True, "status": "completed"}
    none = _facts("get_validation", {"status": "completed"}, "split")
    assert "validation_labels_present" not in none
    no_labels = {"status": "completed", "report": {"labels_present": False}}
    assert _facts("get_validation", no_labels, "split")["validation_labels_present"] is False


def test_leakage_facts_read_the_fields_the_real_tool_returns():
    # The exact keys of ``get_leakage_findings`` (tools_experiments.py).
    output = {
        "experiment_id": "exp_1",
        "target_column": "y",
        "findings": [{"feature": "a"}, {"feature": "b"}],
        "feature_risks": [{"feature": "a"}, {"feature": "b"}, {"feature": "c"}],
    }
    assert _facts("get_leakage_findings", output, "leakage") == {
        "leakage_findings": 2,
        "feature_risks": 3,
        "checks_reported": False,  # the tool does not say which checks ran: no evidence
    }


def test_a_baseline_of_only_empty_values_is_no_evidence():
    empty = {"result": {"naive_baseline": {"rmse": None, "note": ""}}}
    assert _facts("get_free_form_run", empty, "baseline") is None
    zero = {"result": {"naive_baseline": {"rmse": 0}}}
    assert _facts("get_free_form_run", zero, "baseline") == {"naive_baseline": {"rmse": 0}}


# ------------------------------------------------------------------ S-2
def _stop_member(service, member_id, limit="max_converse_turns"):
    with service.store.transaction(member_id) as s:
        s.status = SessionStatus.WAITING_FOR_USER
        s.transcript.append(
            type(s.transcript[0])(
                seq=s.next_seq,
                at=s.updated_at,
                kind="limit_stop",
                text="limit",
                data={"limit": limit},
            )
        )
        s.next_seq += 1


def test_a_member_stopped_at_a_limit_can_be_raised_and_resumed_by_agent_id():
    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    kids = service.store.load(sid).session.team.children
    before = service.store.load(sid).session.limits.max_converse_turns
    _stop_member(service, kids[0])
    service.continue_after_limit(ALICE, sid, "max_converse_turns", 5, agent_id=kids[0])
    member = service.store.load(kids[0]).session
    assert member.limits.max_converse_turns == before + 5
    assert member.status is not SessionStatus.WAITING_FOR_USER
    assert service.store.load(sid).session.limits.max_converse_turns == before + 5


def test_continue_after_limit_with_a_wrong_agent_or_owner_is_refused():
    service, sid, _ = _lead_with_card()
    service.loop.run(sid, "h")
    kids = service.store.load(sid).session.team.children
    _stop_member(service, kids[0])
    with pytest.raises(NotFoundError):
        service.continue_after_limit(ALICE, sid, "max_converse_turns", 5, agent_id="ses_nope")
    with pytest.raises(Exception) as err:
        service.continue_after_limit(BOB, sid, "max_converse_turns", 5, agent_id=kids[0])
    assert not isinstance(err.value, AssertionError)
    assert service.store.load(kids[0]).session.status is SessionStatus.WAITING_FOR_USER


# ------------------------------------------------------------------ N-2
def test_the_ledger_stays_dirty_when_the_save_fails_and_is_cleared_when_it_works():
    service, sid, _ = _lead_with_card()
    lead = service.store.load(sid).session
    ledger = service.team.ledger_for(lead)
    ledger.dirty = True
    real = service.store.put_team_ledger

    def failing(*args, **kwargs):
        raise SessionPersistError("down")

    service.store.put_team_ledger = failing
    service.team.flush_dirty()
    assert ledger.dirty
    service.store.put_team_ledger = real
    service.team.flush_dirty()
    assert not ledger.dirty
