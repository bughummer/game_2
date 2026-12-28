"""Steering: a message sent while the agent works is taken at its next model step."""

from __future__ import annotations

import pytest

from backend.agent.context import build_messages
from backend.agent.converse import TextBlock, ToolResultBlock
from backend.agent.steer import MAX_UNTAKEN_STEERS, STEER_PREFIX
from backend.errors import AuthorizationError, ConflictError
from ml_engine.contracts.agent import SessionStatus, TranscriptEntry
from tests.agent.test_context_compaction import NOW, _session
from tests.agent.test_service import ALICE, BOB, PLAN, _service
from tests.support.scripted_converse import (
    ScriptedFakeConverseClient,
    ScriptStep,
    text_turn,
    tool_turn,
)


def _texts(message) -> list[str]:
    return [b.text for b in message.blocks if isinstance(b, TextBlock)]


class _SteeringClient(ScriptedFakeConverseClient):
    """Sends a steer while model call number ``at`` is in flight."""

    def __init__(self, steps, service, at: int, text: str):
        super().__init__(steps=steps)
        self.service, self.at, self.text, self.sid = service, at, text, ""

    def converse(self, **kwargs):
        if len(self.requests) + 1 == self.at:
            self.service.send_message(ALICE, self.sid, self.text)
        return super().converse(**kwargs)


def _run(at: int, steps):
    service, _, _, _ = _service()
    client = _SteeringClient([ScriptStep(t) for t in steps], service, at, "use AUC instead")
    service.loop._converse = client
    return service, client


def _create(service, client):
    # create_session runs the loop inline; the id is only known afterwards, so look it up first.
    original = service._store.create

    def create(session):
        client.sid = session.session_id
        return original(session)

    service._store.create = create
    return service.create_session(ALICE, "predict churn")


def test_steer_during_model_call_is_not_lost_and_keeps_the_epoch():
    service, client = _run(2, [tool_turn(PLAN), text_turn("Done."), text_turn("Using AUC.")])
    view = _create(service, client)
    assert view.status is SessionStatus.COMPLETED
    assert client.calls == 3  # the reply that raced with the steer did not end the session
    steer = next(e for e in view.transcript if e.data.get("steer"))
    assert steer.text == "use AUC instead"
    assert steer.data["taken_turn"] == 3
    last_user = client.requests[2].messages[-1]
    assert last_user.role == "user" and _texts(last_user) == [STEER_PREFIX + "use AUC instead"]
    # The steer text is not in the request that was already in flight.
    assert "use AUC" not in repr(client.requests[1].messages)
    assert [e.kind for e in view.transcript].count("final_answer") == 1


def test_steer_does_not_bump_epoch_or_set_status():
    service, client = _run(2, [tool_turn(PLAN), text_turn("Done."), text_turn("ok")])
    seen: list[int] = []
    original = service.loop._apply_turn

    def spy(s, turn, **kw):
        seen.append(s.epoch)
        return original(s, turn, **kw)

    service.loop._apply_turn = spy
    _create(service, client)
    assert len(set(seen)) == 1


def test_steer_audited_without_text_and_owner_checked():
    service, client = _run(2, [tool_turn(PLAN), text_turn("Done."), text_turn("ok")])
    view = _create(service, client)
    records = service.audit_trail(ALICE, view.session_id)
    steers = [r for r in records if r.record.event_type == "agent_steer"]
    assert len(steers) == 1
    assert "use AUC" not in steers[0].record.model_dump_json()
    with pytest.raises(AuthorizationError):
        service.send_message(BOB, view.session_id, "hi")


def test_too_many_untaken_steers_are_refused():
    service, _, _, _ = _service()
    view = service.create_session(ALICE, "g")  # no loop result scripted: the session fails
    sid = view.session_id
    with service._store.transaction(sid) as s:
        s.status = SessionStatus.WAITING_FOR_JOB
        for _ in range(MAX_UNTAKEN_STEERS):
            service._add(s, "user_message", text="x", data={"steer": True})
    with pytest.raises(ConflictError) as err:
        service.send_message(ALICE, sid, "one more")
    assert err.value.details["reason"] == "too_many_steers"


def test_steer_while_waiting_for_job_is_stored_without_waking():
    service, _, _, runner = _service()
    sid = service.create_session(ALICE, "g").session_id
    with service._store.transaction(sid) as s:
        s.status = SessionStatus.WAITING_FOR_JOB
    kicks = len(runner.kicked)
    view = service.send_message(ALICE, sid, "hello")
    assert view.status is SessionStatus.WAITING_FOR_JOB
    assert any(e.data.get("steer") for e in view.transcript)
    assert len(runner.kicked) == kicks


def test_steer_between_tool_call_and_result_goes_after_the_results():
    session = _session(turns=1)
    # seq: 1 goal, 2 tool_call, 3 tool_result. Put the steer at seq 3 and shift the result.
    result = session.transcript.pop()
    session.transcript.append(
        TranscriptEntry(
            seq=3, at=NOW, kind="user_message", text="focus on AUC", data={"steer": True}
        )
    )
    result.seq = 4
    session.transcript.append(result)
    messages, _ = build_messages(session, 100_000)
    assert [m.role for m in messages] == ["user", "assistant", "user"]
    blocks = messages[-1].blocks
    assert isinstance(blocks[0], ToolResultBlock)
    assert blocks[-1] == TextBlock(STEER_PREFIX + "focus on AUC")


def test_steer_after_results_is_a_plain_user_text():
    session = _session(turns=1)
    session.transcript.append(
        TranscriptEntry(seq=4, at=NOW, kind="user_message", text="hi", data={"steer": True})
    )
    messages, _ = build_messages(session, 100_000)
    assert isinstance(messages[-1].blocks[0], ToolResultBlock)
    assert messages[-1].blocks[-1] == TextBlock(STEER_PREFIX + "hi")


def test_queued_call_is_deferred_when_a_steer_arrives_before_it_runs():
    service, client = _run(
        2,
        [
            tool_turn(PLAN),
            tool_turn(("tu-1", "list_datasets", {"limit": 10})),
            text_turn("Stopped."),
        ],
    )
    view = _create(service, client)
    assert view.status is SessionStatus.COMPLETED
    result = next(
        e for e in view.transcript if e.kind == "tool_result" and e.tool_call_id == "tu-1"
    )
    assert result.data["state"] == "deferred"
    last = client.requests[2].messages[-1]
    assert isinstance(last.blocks[0], ToolResultBlock)
    assert last.blocks[-1] == TextBlock(STEER_PREFIX + "use AUC instead")


def test_taken_steer_keeps_its_whole_text_in_a_summary():
    from backend.agent.context import _summary_text

    session = _session(turns=1)
    long_text = "word " * 100
    entry = TranscriptEntry(
        seq=9, at=NOW, kind="user_message", text=long_text, data={"steer": True, "taken_turn": 1}
    )
    plain = TranscriptEntry(seq=10, at=NOW, kind="user_message", text=long_text)
    summary = _summary_text(session, [entry, plain], {})
    assert f"user: {long_text}" in summary
    assert summary.count(long_text) == 1  # the plain message is still cut at 200 characters
