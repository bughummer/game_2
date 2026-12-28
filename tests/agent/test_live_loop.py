"""The loop publishes preview events and the store publishes commits (offline)."""

from __future__ import annotations

import itertools

from backend.agent.converse import ConverseTurn
from tests.agent.test_service import ALICE, PLAN, _service
from tests.support.scripted_converse import (
    ScriptedFakeConverseClient,
    ScriptStep,
    text_turn,
    tool_turn,
)


class _StreamingFake(ScriptedFakeConverseClient):
    supports_stream = True

    def converse(self, *, on_event=None, **kwargs) -> ConverseTurn:
        turn = super().converse(**kwargs)
        if on_event is not None:
            if turn.text:
                on_event({"type": "text_delta", "text": turn.text})
                on_event({"type": "text_end"})
            for use in turn.tool_uses:
                on_event({"type": "tool_start", "tool": use.name, "call_id": use.request_id})
        return turn


def test_loop_publishes_text_tool_start_and_commits():
    service, _, _, _ = _service()
    client = _StreamingFake(
        steps=[
            ScriptStep(tool_turn(PLAN, text="Planning now.")),
            ScriptStep(text_turn("All done.")),
        ]
    )
    service.loop._converse = client
    sid = service.create_session(ALICE, "predict churn").session_id
    events = service.live.wait(sid, 0, 0)
    kinds = [e["type"] for e in events]
    assert "tool_start" in kinds and kinds.count("commit") >= 3
    assert (
        "".join(e["text"] for e in events if e["type"] == "text_delta") == "Planning now.All done."
    )
    last = [e for e in events if e["type"] == "commit"][-1]
    assert last["status"] == "completed"
    assert all(e["id"] < f["id"] for e, f in itertools.pairwise(events))


def test_client_without_stream_support_gets_no_on_event():
    service, _, _, _ = _service([text_turn("ok")])
    sid = service.create_session(ALICE, "g").session_id  # the fake has no ``on_event`` parameter
    kinds = {e["type"] for e in service.live.wait(sid, 0, 0)}
    assert kinds == {"commit"}


def test_stream_off_means_no_bus():
    service, _, _, _ = _service(agent_stream=False)
    assert getattr(service, "live", None) is None and service.loop.live is None
