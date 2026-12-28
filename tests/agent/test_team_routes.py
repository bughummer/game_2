"""Team routes: ``?agent=``, ``agent_id`` on approvals, batch and resume, lane events."""

from __future__ import annotations

from backend.agent.converse import ConverseTurn
from backend.agent.live import LiveBus, sse_frames
from backend.agent.team import ConverseClientPool
from ml_engine.contracts.agent import SessionStatus
from tests.agent.team_support import ALICE, CLAUDE, PLAN, RecordingRunner, build_team
from tests.agent.test_agent_routes import BOB, SID, _call, _env
from tests.agent.test_team_approvals import _started
from tests.support.scripted_converse import (
    ScriptedFakeConverseClient,
    ScriptStep,
    text_turn,
    tool_turn,
)

TRAIN = tool_turn(("t1", "train_stub", {"tag": "a"}))


def _team_env(price_table_path):
    """The route env, with its agent service replaced by a team service with two workers.

    The first worker has run to a paid-step card (in the member's own session)."""
    env = _env(price_table_path)
    service, sid, kids, _ = _started([TRAIN, text_turn("ok")])
    env.container.agent = service
    env.service = service
    service.loop.run(kids[0], "hc")
    return env, service, sid, kids


def _card(service, kid):
    return service.store.load(kid).session.approvals[0]


def test_get_lane_returns_that_members_transcript(price_table_path):
    env, _service, sid, kids = _team_env(price_table_path)
    status, view = _call(env, "GET", SID, session_id=sid, query=f"agent={kids[0]}".encode())
    assert status == 200 and view["session_id"] == kids[0]
    assert view["transcript"][0]["kind"] == "user_message"
    assert [a["tool"] for a in view["pending_approvals"]] == ["train_stub"]
    last = view["last_seq"]
    status, later = _call(
        env, "GET", SID, session_id=sid, query=f"agent={kids[0]}&after_seq={last}".encode()
    )
    assert status == 200 and later["transcript"] == []
    status, lead = _call(env, "GET", SID, session_id=sid)  # no agent: the lead, with lanes
    assert lead["session_id"] == sid and {la["agent_id"] for la in lead["team"]["lanes"]} >= set(
        kids
    )
    lane = next(la for la in lead["team"]["lanes"] if la["agent_id"] == kids[0])
    assert lane["pending_approvals"][0]["tool"] == "train_stub" and lane["spend_usd"] == 0.0
    assert lead["team"]["finished"] is False and lead["team"]["limit_usd"] == 10.0


def test_get_lane_of_the_wrong_lead_or_owner_is_refused(price_table_path):
    env, service, sid, kids = _team_env(price_table_path)
    other = service.create_session(ALICE, "another goal").session_id  # no team
    status, body = _call(env, "GET", SID, session_id=other, query=f"agent={kids[0]}".encode())
    assert status == 404 and body["code"] == "NOT_FOUND"
    status, body = _call(env, "GET", SID, session_id=sid, query=b"agent=ses_unknown")
    assert status == 404
    bobs = service.create_session(BOB, "bob's goal").session_id
    status, body = _call(env, "GET", SID, session_id=bobs, query=f"agent={kids[0]}".encode())
    assert status == 403 and body["code"] == "NOT_AUTHORIZED"
    status, body = _call(env, "GET", SID, session_id=sid, query=("agent=" + "x" * 200).encode())
    assert status == 400


def test_approval_route_decides_a_member_card_from_the_lead(price_table_path):
    env, service, sid, kids = _team_env(price_table_path)
    card = _card(service, kids[0])
    path = SID + "/approvals/{approval_id}"
    body = {"decision": "approve", "args_hash": card.args_hash}
    # The member id is checked against the lead and the owner before anything is decided.
    other = service.create_session(ALICE, "another goal").session_id
    status, _ = _call(
        env,
        "POST",
        path,
        body={**body, "agent_id": kids[0]},
        session_id=other,
        approval_id=card.approval_id,
    )
    assert status == 404
    bobs = service.create_session(BOB, "bob's goal").session_id
    status, payload = _call(
        env,
        "POST",
        path,
        body={**body, "agent_id": kids[0]},
        session_id=bobs,
        approval_id=card.approval_id,
    )
    assert status == 403 and payload["code"] == "NOT_AUTHORIZED"
    assert service.store.load(kids[0]).session.approvals[0].status.value == "pending"
    status, payload = _call(
        env,
        "POST",
        path,
        body={**body, "agent_id": 7},
        session_id=sid,
        approval_id=card.approval_id,
    )
    assert status == 400
    status, payload = _call(
        env,
        "POST",
        path,
        body={**body, "agent_id": kids[0]},
        session_id=sid,
        approval_id=card.approval_id,
    )
    assert status == 200 and payload["session_id"] == sid
    assert service.store.load(kids[0]).session.approvals[0].status.value in ("approved", "executed")


def test_batch_route_takes_agent_id(price_table_path):
    env, service, sid, kids = _team_env(price_table_path)
    card = _card(service, kids[0])
    items = [{"approval_id": card.approval_id, "args_hash": card.args_hash}]
    path = SID + "/approvals/batch"
    other = service.create_session(ALICE, "another goal").session_id
    status, _ = _call(
        env, "POST", path, body={"items": items, "agent_id": kids[0]}, session_id=other
    )
    assert status == 404
    bobs = service.create_session(BOB, "bob's goal").session_id
    status, _ = _call(
        env, "POST", path, body={"items": items, "agent_id": kids[0]}, session_id=bobs
    )
    assert status == 403
    status, payload = _call(
        env, "POST", path, body={"items": items, "agent_id": kids[0]}, session_id=sid
    )
    assert status == 200 and payload["session_id"] == sid
    assert service.store.load(kids[0]).session.approvals[0].status.value in ("approved", "executed")


def test_resume_route_takes_agent_id_in_the_query(price_table_path):
    env, service, sid, kids = _team_env(price_table_path)
    with service.store.transaction(kids[1]) as c:
        c.status = SessionStatus.WAITING_FOR_JOB
    path = SID + "/resume"
    other = service.create_session(ALICE, "another goal").session_id
    status, _ = _call(
        env, "POST", path, body={}, session_id=other, query=f"agent_id={kids[1]}".encode()
    )
    assert status == 404
    bobs = service.create_session(BOB, "bob's goal").session_id
    status, _ = _call(
        env, "POST", path, body={}, session_id=bobs, query=f"agent_id={kids[1]}".encode()
    )
    assert status == 403
    status, payload = _call(
        env, "POST", path, body={}, session_id=sid, query=f"agent_id={kids[1]}".encode()
    )
    assert status == 200 and payload["session_id"] == sid
    assert service.store.load(kids[1]).session.status is SessionStatus.RUNNING


# ------------------------------------------------------------------ live events per lane


class _Streaming(ScriptedFakeConverseClient):
    supports_stream = True

    def converse(self, *, on_event=None, **kwargs) -> ConverseTurn:
        turn = super().converse(**kwargs)
        if on_event is not None and turn.text:
            on_event({"type": "text_delta", "text": turn.text})
            on_event({"type": "text_end"})
        return turn


def test_member_drafts_and_commits_reach_the_leads_stream_tagged_with_the_member():
    runner = RecordingRunner()
    service, *_ = build_team(
        lead_steps=[
            tool_turn(
                PLAN,
                (
                    "tu-sw",
                    "start_workers",
                    {"workers": [{"label": "A", "brief": "x"}, {"label": "B", "brief": "y"}]},
                ),
            )
        ],
        runner=runner,
    )
    runner.bind(service.loop)
    worker = _Streaming([ScriptStep(text_turn("Worker draft text."))], model_id=CLAUDE)
    service.loop.clients = ConverseClientPool(service.loop._converse, lambda mid: worker)
    sid = service.create_session(ALICE, "g").session_id
    service.loop.run(sid, "h")
    card = service.get_session(ALICE, sid).pending_approvals[0]
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    service.loop.run(sid, "h")
    kid = service.store.load(sid).session.team.children[0]
    service.loop.run(kid, "hc")
    events = service.live.wait(sid, 0, 0)
    mine = [e for e in events if e.get("agent") == kid]
    assert any(
        e["type"] == "text_delta" and e["text"] == "Worker draft text." and e["draft"] for e in mine
    )
    assert any(e["type"] == "commit" for e in mine)
    assert not service.live.wait(kid, 0, 0)  # nothing on the member's own ring
    assert all(e.get("agent") in (None, "lead", kid) or e["type"] == "commit" for e in events)


def test_the_stream_ends_on_the_leads_terminal_commit_not_a_members():
    bus = LiveBus()
    frames = sse_frames(bus, "lead", 0, ping_seconds=0.01)
    bus.publish("lead", {"type": "commit", "agent": "ses_member", "status": "completed"})
    assert '"agent":"ses_member"' in next(frames)  # a member finishing does not end the stream
    bus.publish("lead", {"type": "commit", "status": "completed"})
    rest = [f for f in frames if not f.startswith(": ping")]
    assert len(rest) == 1  # the lead's own terminal commit is the last frame
