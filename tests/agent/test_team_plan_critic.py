"""The plan critic: runs before the worker card and may hold it until the owner approves."""

from __future__ import annotations

import json
from typing import Any

import pytest

from backend.agent import critic as critic_mod
from backend.agent.context import build_messages
from backend.agent.converse import ConverseError, ConverseMessage, TextBlock, ToolDefinition
from backend.agent.team import TeamSettings
from ml_engine.contracts.agent import CallState, SessionStatus
from tests.agent.team_support import ALICE, CLAUDE, NOVA, PLAN, build_team, pending_card
from tests.support.scripted_converse import RecordedRequest, text_turn, tool_turn

DEFAULT = "us.mistral.mistral-large-2407-v1:0"
SECRET_URI = "s3://corp-bucket/private/rows.parquet"
SECRET_KEY = "AKIAABCDEFGHIJKLMNOP"
OBJECTION = "The split is not described, so a leak into the test rows cannot be ruled out."
FULL_PLAN = {
    "goal": "Compare two model families on churn.",
    "leakage": "Drop id columns and run the leakage screen first.",
    "split": "Stratified 80/20 split, fixed seed.",
    "metric": "AUC, because the classes are imbalanced.",
    "baseline": "A majority-class dummy model.",
    "comparison": "Same data, split and feature set for both workers.",
}


def _start(plan: dict | None = None, call_id: str = "tu-sw", brief: str = "BRIEF_ALPHA"):
    args: dict[str, Any] = {
        "workers": [{"label": "A", "brief": brief}, {"label": "B", "brief": "BRIEF_BETA"}]
    }
    if plan is not None:
        args["plan"] = plan
    return (call_id, "start_workers", args)


class PlanFake:
    """The plan critic's model: answers each checklist item, or fails when asked to."""

    def __init__(self, verdicts: dict[str, str] | None = None, fail: bool = False) -> None:
        self.model_id = DEFAULT
        self.verdicts = verdicts or {}
        self.fail = fail
        self.requests: list[RecordedRequest] = []

    def converse(
        self,
        *,
        system: str,
        messages: list[ConverseMessage],
        tools: list[ToolDefinition],
        max_tokens: int,
        **_: Any,
    ):
        self.requests.append(RecordedRequest(system, tuple(messages), tuple(tools), max_tokens))
        if self.fail:
            raise ConverseError("model unavailable")
        goal = messages[0].blocks[0]
        assert isinstance(goal, TextBlock)
        body = json.loads(goal.text[goal.text.index("{") :])["untrusted_data"]["data"]
        items = []
        for row in body["checklist"]:
            if row["evidence"]:
                items.append(
                    {
                        "item": row["item"],
                        "verdict": self.verdicts.get(row["item"], "ok"),
                        "note": "Read the plan.",
                        "evidence_call_id": row["evidence"][0]["call_id"],
                    }
                )
            else:
                items.append({"item": row["item"], "verdict": "no_evidence", "note": ""})
        args = {"items": items, "strongest_objection": OBJECTION, "would_change_pick": "yes"}
        return tool_turn(("pc-submit", "submit_critique", args), model_id=DEFAULT)


def _worker(prefix: str):
    return [
        tool_turn((f"{prefix}a", "get_number", {"name": "auc"})),
        tool_turn(
            (
                f"{prefix}b",
                "submit_report",
                {
                    "summary": "Done.",
                    "claims": [{"text": "AUC is 0.91", "call_ids": [f"{prefix}a"]}],
                },
            )
        ),
    ]


def _flow(
    *,
    plan_critic: bool = True,
    critic: bool = True,
    mode: str = "supervised",
    fake: PlanFake | None = None,
    starts: list | None = None,
):
    fake = fake or PlanFake()
    lead_steps = [
        tool_turn(PLAN, s, text="Plan.") if i == 0 else tool_turn(s)
        for i, s in enumerate(starts or [_start(FULL_PLAN)])
    ]
    lead_steps.append(text_turn("Done."))
    service, _, _lead, _clients, _ = build_team(
        lead_steps=lead_steps,
        fakes={CLAUDE: _worker("w1"), NOVA: _worker("w2"), DEFAULT: fake},
        agent_model_id=DEFAULT,
        agent_team_critic=critic,
        agent_team_plan_critic=plan_critic,
    )
    extra = {"autopilot_max_spend_usd": 9.0} if mode == "autopilot" else {}
    sid = service.create_session(ALICE, "compare", mode=mode, **extra).session_id
    return service, sid, fake


def _engine_calls(service, sid, tool):
    lead = service.store.load(sid).session
    return [
        e
        for e in lead.transcript
        if e.kind == "tool_call" and e.data.get("by") == "engine" and e.data.get("tool") == tool
    ]


def _plan_critic_session(service, sid):
    lead = service.store.load(sid).session
    return service.store.load(lead.team.plan_critic_id).session


def test_off_keeps_the_old_behaviour():
    service, sid, fake = _flow(plan_critic=False)
    card = pending_card(service, ALICE, sid)
    assert card.tool == "start_workers"
    assert "plan_critic" not in card.review
    assert not _engine_calls(service, sid, "start_plan_critic") and not fake.requests
    lead = service.store.load(sid).session
    assert lead.team is None
    names = {
        d.name
        for d in service.loop._registry.definitions(lambda spec: service.team.allows(lead, spec))
    }
    assert "start_plan_critic" not in names
    assert service.get_session(ALICE, sid).status is SessionStatus.WAITING_FOR_APPROVAL


def test_setting_dependency_plan_critic_needs_the_critic_setting():
    class _S:
        agent_team_critic = False
        agent_team_plan_critic = True

    assert TeamSettings.from_settings(_S()).plan_critic is False
    _S.agent_team_critic = True
    assert TeamSettings.from_settings(_S()).plan_critic is True
    service, sid, fake = _flow(plan_critic=True, critic=False)
    assert pending_card(service, ALICE, sid).tool == "start_workers"
    assert not _engine_calls(service, sid, "start_plan_critic") and not fake.requests


def test_all_ok_shows_the_normal_card_with_the_result_and_runs_once():
    service, sid, _ = _flow()
    card = pending_card(service, ALICE, sid)
    assert card.tool == "start_workers"
    pc = card.review["plan_critic"]
    assert pc["state"] == "done" and pc["held"] is False
    assert {i["item"] for i in pc["items"]} == set(critic_mod.PLAN_CHECKLIST)
    assert len(_engine_calls(service, sid, "start_plan_critic")) == 1
    view = service.get_session(ALICE, sid)
    assert (
        view.team.plan_critic.state == "done" and view.status is SessionStatus.WAITING_FOR_APPROVAL
    )
    lead = service.store.load(sid).session
    assert not service.team.has_workers(lead)
    plan_lane = [lane for lane in view.team.lanes if lane.label == "Plan critic"]
    assert len(plan_lane) == 1 and plan_lane[0].role == "critic"
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    assert len(service.store.load(sid).session.team.children) == 3  # plan critic + 2 workers
    assert len(_engine_calls(service, sid, "start_plan_critic")) == 1


def test_a_concern_holds_the_start_even_in_autopilot():
    service, sid, _ = _flow(mode="autopilot", fake=PlanFake({"split": "concern"}))
    view = service.get_session(ALICE, sid)
    assert view.status is SessionStatus.WAITING_FOR_APPROVAL
    card = pending_card(service, ALICE, sid)
    pc = card.review["plan_critic"]
    assert pc["held"] is True and pc["strongest_objection"] == OBJECTION
    assert [i["item"] for i in pc["items"] if i["verdict"] == "concern"] == ["split"]
    assert "objects" in pc["note"]
    lead = service.store.load(sid).session
    assert not service.team.has_workers(lead)  # nothing started
    assert view.team.plan_critic.items[1]["verdict"] == "concern"


def test_approving_anyway_starts_the_workers():
    service, sid, _ = _flow(fake=PlanFake({"metric": "concern"}))
    card = pending_card(service, ALICE, sid)
    assert card.review["plan_critic"]["held"] is True
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    lead = service.store.load(sid).session
    assert service.team.has_workers(lead) and len(service.team.worker_sessions(lead)) == 2


def test_decline_tells_the_lead_and_a_revised_plan_does_not_run_the_critic_again():
    revised = {**FULL_PLAN, "split": "Stratified 80/20 split, fixed seed, grouped by customer."}
    service, sid, fake = _flow(
        fake=PlanFake({"split": "concern"}),
        starts=[_start(FULL_PLAN), _start(revised, call_id="tu-sw2")],
    )
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "reject", args_hash=card.args_hash)
    lead = service.store.load(sid).session
    told = json.dumps(build_messages(lead, 100_000)[0], default=str)
    assert "plan critic had objected" in told and "Revise the plan" in told
    assert any(r.tool == "start_workers" and r.state is CallState.REJECTED for r in lead.tool_calls)
    # The lead revised: a new card appears, the critic did not run again, nothing is held again.
    card2 = pending_card(service, ALICE, sid)
    assert card2.tool == "start_workers" and card2.review["plan_critic"]["held"] is False
    assert len(_engine_calls(service, sid, "start_plan_critic")) == 1 and len(fake.requests) == 1


def test_a_failed_critic_does_not_block():
    service, sid, _ = _flow(fake=PlanFake(fail=True))
    card = pending_card(service, ALICE, sid)
    pc = card.review["plan_critic"]
    assert card.tool == "start_workers" and pc["state"] == "failed" and pc["held"] is False
    assert "did not finish" in pc["note"]
    assert service.get_session(ALICE, sid).team.plan_critic.state == "failed"
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    assert service.team.has_workers(service.store.load(sid).session)


def test_packet_is_built_from_the_plan_only_and_scrubbed():
    plan = {"goal": f"Churn. See {SECRET_URI}", "metric": f"AUC {SECRET_KEY}"}
    brief = f"Train on {SECRET_URI} with key {SECRET_KEY}"
    service, sid, fake = _flow(starts=[_start(plan, brief=brief)])
    critic = _plan_critic_session(service, sid)
    seen = json.dumps(
        [
            [getattr(b, "text", None) or getattr(b, "content", None) for b in m.blocks]
            for r in fake.requests
            for m in r.messages
        ],
        default=str,
    )
    stored = json.dumps(critic.team.packet) + critic.goal + seen
    assert "s3://" not in stored and "corp-bucket" not in stored and SECRET_KEY not in stored
    assert critic.team.critic_stage == "plan" and critic.team.role == "critic"
    rows = {r["item"]: r for r in critic.team.packet["checklist"]}
    assert set(rows) == set(critic_mod.PLAN_CHECKLIST)
    assert rows["metric"]["status"] == "evidence"
    for item in ("leakage_risk", "split", "baseline_planned"):  # the plan says nothing
        assert rows[item]["status"] == "no evidence" and rows[item]["evidence"] == []
    assert rows["fair_comparison"]["evidence"][0]["call_id"] == critic_mod.PLAN_BRIEFS_ID
    assert {t.name for t in fake.requests[0].tools} == {"get_critic_evidence", "submit_critique"}
    answered = {i.item: i.verdict for i in critic.team.critique.items}
    assert answered["split"] == "no_evidence" and answered["metric"] == "ok"


def test_the_plan_critic_cannot_start_agents_and_its_turns_count_in_the_ledger():
    service, sid, _ = _flow()
    critic = _plan_critic_session(service, sid)
    lead = service.store.load(sid).session
    assert critic.status is SessionStatus.COMPLETED and critic.counters.converse_turns == 1
    ledger = service.team.ledger_for(lead)
    assert ledger.turns == lead.counters.converse_turns + critic.counters.converse_turns
    allowed = {
        d.name
        for d in service.loop._registry.definitions(lambda spec: service.team.allows(critic, spec))
    }
    assert allowed == {"get_critic_evidence", "submit_critique"}


def test_plan_items_are_not_accepted_from_the_end_stage_and_the_other_way_round():
    service, sid, _ = _flow()
    critic = _plan_critic_session(service, sid)
    spec = service.loop._registry.get("submit_critique")
    from backend.agent.tools import ToolContext
    from backend.errors import ValidationError

    ctx = ToolContext(session=critic, principal=None, services=None, team=service.team)
    items = [{"item": n, "verdict": "no_evidence", "note": ""} for n in critic_mod.CHECKLIST]
    args = {"items": items, "strongest_objection": "x", "would_change_pick": "no"}
    with pytest.raises(ValidationError):
        spec.handler(ctx, spec.input_model(**args))  # end-stage items on a plan critic


def test_settings_env_and_docs():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    env = (root / "infra/server/ml-factory.env.example").read_text(encoding="utf-8")
    readme = (root / "infra/server/README.md").read_text(encoding="utf-8")
    assert (
        "ML_FACTORY_AGENT_TEAM_PLAN_CRITIC" in env and "ML_FACTORY_AGENT_TEAM_PLAN_CRITIC" in readme
    )
    from backend.config import Settings

    assert Settings.model_fields["agent_team_plan_critic"].default is False
