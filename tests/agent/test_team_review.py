"""The reviewer is code-driven and independent: packet, evidence, verdict rules, final answer."""

from __future__ import annotations

import json

import pytest

from backend.agent.team import model_family
from backend.agent.tools import ToolContext
from backend.errors import ValidationError
from ml_engine.contracts.agent import CallState, SessionStatus
from tests.agent.team_support import (
    ALICE,
    CLAUDE,
    NOVA,
    PLAN,
    ReviewerFake,
    build_team,
    pending_card,
)
from tests.support.scripted_converse import text_turn, tool_turn

REVIEW_MODEL = "us.mistral.mistral-large-2407-v1:0"
WORKER_TEXT = "WORKER_PRIVATE_REASONING_8841"
START = (
    "tu-sw",
    "start_workers",
    {
        "workers": [
            {"label": "A", "brief": "BRIEF_ALPHA_TASK"},
            {"label": "B", "brief": "BRIEF_BETA_TASK"},
        ]
    },
)


def _worker(prefix: str, claims: list[dict]):
    return [
        tool_turn((f"{prefix}a", "get_number", {"name": "auc"}), text=WORKER_TEXT),
        tool_turn((f"{prefix}b", "submit_report", {"summary": "Done.", "claims": claims})),
    ]


def _flow(lead_final="Final: the AUC is 0.91.", reviewer=None, decide_review="approve", **kw):
    lead_steps = [
        tool_turn(PLAN, START, text="Plan."),
        tool_turn(("tu-gr", "get_worker_reports", {})),
        text_turn("The AUC is 0.91."),
        text_turn(lead_final),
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
        REVIEW_MODEL: reviewer or ReviewerFake(model_id=REVIEW_MODEL),
    }
    service, _, _lead, clients, _ = build_team(
        lead_steps=lead_steps, fakes=fakes, agent_model_id=REVIEW_MODEL, **kw
    )
    sid = service.create_session(ALICE, "compare").session_id
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    review_card = pending_card(service, ALICE, sid)
    assert review_card.tool == "start_review"
    service.decide_approval(
        ALICE, sid, review_card.approval_id, decide_review, args_hash=review_card.args_hash
    )
    return service, sid, clients


def _reviewer(service, sid):
    lead = service.store.load(sid).session
    return next(
        s
        for s in (service.store.load(c).session for c in lead.team.children)
        if s.team.role == "reviewer"
    )


def test_reviewer_gets_no_worker_text_brief_or_storage_uri():
    service, sid, clients = _flow()
    fake = clients[REVIEW_MODEL]
    assert fake.requests, "the reviewer ran"
    everything = json.dumps(
        [
            [getattr(b, "text", None) or getattr(b, "content", None) for b in m.blocks]
            for r in fake.requests
            for m in r.messages
        ],
        default=str,
    )
    assert WORKER_TEXT not in everything  # the worker's assistant text
    assert "BRIEF_ALPHA_TASK" not in everything and "BRIEF_BETA_TASK" not in everything
    assert "s3://" not in everything and "corp-bucket" not in everything  # no storage URI
    reviewer = _reviewer(service, sid)
    assert "s3://" not in reviewer.model_dump_json() or "s3://" not in json.dumps(
        reviewer.team.packet
    )
    assert "[redacted-uri]" in json.dumps(reviewer.team.packet)
    # What it does see: claims and the scrubbed results of the workers' own calls.
    assert "Recall is 0.77" in everything and "untrusted_data" in everything


def test_reviewer_tools_are_evidence_and_verdict_only():
    _service, _sid, clients = _flow()
    tools = {d.name for d in clients[REVIEW_MODEL].requests[0].tools}
    assert tools == {"get_review_evidence", "submit_review"}  # it reads nothing but its packet
    assert not tools & {
        "get_number",
        "train_stub",
        "start_workers",
        "start_review",
        "submit_report",
        "get_worker_reports",
        "submit_plan",
        "ask_user",
    }


def _ctx(service, session):
    return ToolContext(session=session, principal=None, services=None, team=service.team)


def test_evidence_serves_only_the_calls_of_its_packet():
    service, sid, _ = _flow()
    reviewer = _reviewer(service, sid)
    spec = service.loop._registry.get("get_review_evidence")
    worker_id, entry = next(iter(reviewer.team.packet.items()))
    call_id = next(iter(entry["calls"]))
    out = spec.handler(
        _ctx(service, reviewer), spec.input_model(agent_id=worker_id, call_id=call_id)
    )
    assert out.data["tool"] == "get_number" and "untrusted_data" in out.data["result"]
    for bad in (
        {"agent_id": worker_id, "call_id": "not-a-call"},
        {"agent_id": "ses_other", "call_id": call_id},
        {"agent_id": sid, "call_id": "tu-gr"},  # the lead's own call
    ):
        with pytest.raises(ValidationError):
            spec.handler(_ctx(service, reviewer), spec.input_model(**bad))


def test_submit_review_rules():
    service, sid, _ = _flow()
    reviewer = _reviewer(service, sid)
    spec = service.loop._registry.get("submit_review")
    packet = reviewer.team.packet
    first_id, second_id = list(packet)
    read = {
        (r.arguments["agent_id"], r.arguments["call_id"])
        for r in reviewer.tool_calls
        if r.tool == "get_review_evidence"
    }
    assert len(read) == 2  # the fake read the first call of each worker

    def verdict(worker, claim, kind, evidence=None):
        return {
            "agent_id": worker,
            "claim_id": claim,
            "verdict": kind,
            "evidence_call_id": evidence,
        }

    def submit(verdicts):
        return spec.handler(_ctx(service, reviewer), spec.input_model(verdicts=verdicts))

    ev1 = next(c for w, c in read if w == first_id)
    ev2 = next(c for w, c in read if w == second_id)
    complete = [
        verdict(first_id, "c1", "supported", ev1),
        verdict(second_id, "c1", "supported", ev2),
        verdict(second_id, "c2", "contradicted"),
    ]
    assert len(submit(complete).data["verdicts"]) == 3
    with pytest.raises(ValidationError, match=r"(?i)every claim"):
        submit(complete[:2])  # a claim left out is not accepted
    with pytest.raises(ValidationError, match=r"(?i)once"):
        submit([*complete, complete[0]])
    with pytest.raises(ValidationError):
        submit([*complete[:2], verdict(second_id, "zz", "unsupported")])  # not a claim
    with pytest.raises(ValidationError, match="evidence_call_id"):
        submit([verdict(first_id, "c1", "supported"), *complete[1:]])  # needs evidence
    with pytest.raises(ValidationError, match=r"(?i)cites"):
        submit([verdict(first_id, "c1", "supported", ev2), *complete[1:]])  # another worker's call
    with pytest.raises(ValidationError, match=r"(?i)read"):
        submit([*complete[:2], verdict(second_id, "c2", "contradicted", "never-read")])


def test_a_worker_report_may_cite_only_its_own_successful_calls():
    service, sid, _ = _flow()
    kids = service.store.load(sid).session.team.children
    worker = service.store.load(kids[0]).session
    spec = service.loop._registry.get("submit_report")
    args = spec.input_model(summary="s", claims=[{"text": "t", "call_ids": ["tu-gr"]}])
    with pytest.raises(ValidationError, match="not one of your"):
        spec.handler(_ctx(service, worker), args)
    own = spec.input_model(summary="s", claims=[{"text": "AUC is 0.42", "call_ids": ["w1a"]}])
    out = spec.handler(_ctx(service, worker), own)
    assert out.data["claims"][0]["unverified_numbers"] == ["0.42"]  # checked by code


def test_final_answer_shows_unsupported_claims_and_checks_numbers():
    service, sid, _ = _flow(lead_final="The AUC is 0.91. The recall is 0.55.")
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.COMPLETED
    notes = view.final_answer.notes
    assert any("claim unsupported" in n and "Recall is 0.77" in n for n in notes)
    assert any("numbers not found" in n and "0.77" in n for n in notes)
    # 0.91 is an engine number of a worker; 0.55 is nobody's, so it is marked.
    assert [s.status for s in view.final_answer.sentences] == ["verified", "unverified"]


def test_lead_numbers_verify_against_the_workers_engine_results():
    service, sid, _ = _flow(lead_final="The AUC is 0.91.")
    sentences = service.get_session(ALICE, sid).final_answer.sentences
    assert [s.status for s in sentences] == ["verified"]  # 0.91 came from a worker's tool


def test_a_declined_review_is_stated_and_not_forced_again():
    service, sid, _ = _flow(decide_review="reject", lead_final="Final: the AUC is 0.91.")
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.COMPLETED
    assert view.team.review.state == "none"
    assert any("claim not reviewed" in n for n in view.final_answer.notes)


def test_the_lead_cannot_complete_before_the_review():
    service, sid, _ = _flow()
    lead = service.store.load(sid).session
    # The lead's third turn was a plain text answer; the engine queued the review instead.
    engine_calls = [
        e for e in lead.transcript if e.kind == "tool_call" and e.data.get("by") == "engine"
    ]
    assert len(engine_calls) == 1 and engine_calls[0].data["tool"] == "start_review"
    assert any(r.tool == "start_review" and r.state is CallState.SUCCEEDED for r in lead.tool_calls)


@pytest.mark.parametrize(
    ("ids", "authors", "expected", "same"),
    [
        ([CLAUDE, NOVA], [CLAUDE], NOVA, False),
        ([CLAUDE, NOVA], [CLAUDE, NOVA], REVIEW_MODEL, False),  # falls back to the default
        ([CLAUDE], [CLAUDE], "us.anthropic.claude-haiku", True),
        ([], [CLAUDE], "us.anthropic.claude-haiku", True),
    ],
)
def test_reviewer_model_prefers_another_family_else_flags_same_model(ids, authors, expected, same):
    default = "us.anthropic.claude-haiku" if expected.endswith("haiku") else REVIEW_MODEL
    service, *_ = build_team(team_models=",".join(ids), agent_model_id=default)
    model_id, same_model = service.team.reviewer_model(authors)
    assert (model_id, same_model) == (expected, same)
    assert model_family(model_id) == model_family(expected)
