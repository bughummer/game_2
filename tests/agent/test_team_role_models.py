"""Per-role model settings: lead, workers, reviewer, critic (empty keeps today's pick)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.agent.team import ConverseClientPool
from backend.agent.wiring import default_converse_client
from ml_engine.contracts.agent import SessionStatus
from tests.agent.team_support import ALICE, CLAUDE, NOVA, PLAN, build_team, pending_card
from tests.agent.test_service import _settings
from tests.agent.test_team_critic import DEFAULT, START, DualFake, _worker
from tests.support.scripted_converse import text_turn, tool_turn

HAIKU = "us.anthropic.claude-haiku"
LLAMA = "us.meta.llama3-1-70b"
LEAD = "us.anthropic.claude-opus-9"


def _team(**kw):
    service, *_ = build_team(**kw)
    return service.team


def _lead(model_id: str = ""):
    return SimpleNamespace(team=None, model_id=model_id)


def test_new_settings_default_to_empty_and_change_nothing():
    s = _settings()
    assert s.agent_lead_model_id == s.agent_worker_model_ids == ""
    assert s.agent_reviewer_model_id == s.agent_critic_model_id == ""
    team = _team(agent_model_id=HAIKU)
    assert team.pick_models([None, None, None]) == [CLAUDE, NOVA, CLAUDE]
    assert team.pick_models(["amazon"]) == [NOVA]
    assert team.reviewer_model([CLAUDE]) == (NOVA, False)
    assert team.critic_model(_lead(CLAUDE), []) == (NOVA, False)


def test_worker_pool_replaces_the_team_list_and_families_still_work():
    team = _team(agent_worker_model_ids=f" {LLAMA}, {HAIKU},{LLAMA}")
    assert team.pick_models([None, None, None]) == [LLAMA, HAIKU, LLAMA]
    assert team.pick_models(["anthropic"]) == [HAIKU]
    assert _settings(agent_worker_model_ids=f"{LLAMA},{HAIKU}").agent_worker_model_id_list == [
        LLAMA,
        HAIKU,
    ]
    many = ",".join(f"v{i}.model.x" for i in range(9))
    assert len(_settings(agent_worker_model_ids=many).agent_worker_model_id_list) == 6


def test_reviewer_and_critic_picks_report_family_overlap_honestly():
    team = _team(agent_reviewer_model_id=HAIKU, agent_critic_model_id=LLAMA)
    assert team.reviewer_model([CLAUDE]) == (HAIKU, True)  # same family as an author
    assert team.reviewer_model([NOVA]) == (HAIKU, False)
    assert team.critic_model(_lead(CLAUDE), []) == (LLAMA, False)
    assert team.critic_model(_lead(LLAMA), []) == (LLAMA, True)


def test_critic_counts_the_configured_lead_before_its_first_turn():
    team = _team(agent_lead_model_id=LEAD, agent_critic_model_id=HAIKU)
    assert team.critic_model(_lead(""), []) == (HAIKU, True)  # lead and critic: anthropic


def test_lead_model_replaces_the_agent_model_for_the_lead_client_only():
    assert default_converse_client(_settings(agent_model_id=HAIKU)).model_id == HAIKU
    client = default_converse_client(_settings(agent_model_id=HAIKU, agent_lead_model_id=LEAD))
    assert client.model_id == LEAD
    # Workers without a pick still fall back to the agent model, not the lead's.
    team = _team(agent_model_id=HAIKU, agent_lead_model_id=LEAD, team_models="")
    assert team.pick_models([None, None]) == [HAIKU, HAIKU]


def test_role_model_ids_are_validated_with_counts_and_no_values_in_messages():
    def problems(**kw) -> list[str]:
        return [p for p in _settings(**kw).problems() if any(k in p for k in ("LEAD_", "WORKER_", "REVIEWER_", "CRITIC_"))]

    assert problems() == []
    assert problems(agent_lead_model_id=LEAD, agent_reviewer_model_id=HAIKU) == []
    bad = "bad id!!secret"
    found = problems(
        agent_lead_model_id=bad,
        agent_worker_model_ids=bad,
        agent_reviewer_model_id=bad,
        agent_critic_model_id=bad,
    )
    assert len(found) == 4 and not any("secret" in p for p in found)
    many = ",".join(f"v{i}.model.x" for i in range(8))
    assert any("more than 6" in p for p in problems(agent_worker_model_ids=many))


def test_a_worker_never_gets_the_lead_model_from_the_pool_or_the_loop():
    lead_client = SimpleNamespace(model_id=LEAD)
    made: list[str] = []

    def factory(model_id):
        made.append(model_id)
        return SimpleNamespace(model_id=model_id)

    pool = ConverseClientPool(lead_client, factory)
    assert pool.get(LEAD) is lead_client and pool.get("") is lead_client
    assert pool.get(HAIKU).model_id == HAIKU and made == [HAIKU]

    service, *_ = build_team(agent_lead_model_id=LEAD, agent_model_id=HAIKU)
    loop = service.loop
    loop.clients = pool
    worker = SimpleNamespace(team=SimpleNamespace(role="worker", model_id=HAIKU))
    assert loop._client_for(worker).model_id == HAIKU
    assert loop._client_for(SimpleNamespace(team=None)) is loop._converse


@pytest.mark.parametrize("blank", ["", "   ", "\t "])
def test_blank_role_settings_count_as_empty(blank):
    team = _team(
        agent_lead_model_id=blank,
        agent_reviewer_model_id=blank,
        agent_critic_model_id=blank,
        agent_worker_model_ids=blank,
        agent_model_id=HAIKU,
    )
    assert team.settings.lead_model_id == team.settings.reviewer_model_id == ""
    assert team.settings.critic_model_id == ""
    assert team.pick_models([None, None]) == [CLAUDE, NOVA]  # the team list, not the blank pool
    client = default_converse_client(_settings(agent_lead_model_id=blank, agent_model_id=HAIKU))
    assert client.model_id == HAIKU


def test_bad_role_id_with_teams_enabled_is_reported_once():
    s = _settings(agent_team_enabled=True, agent_lead_model_id="bad id!!")
    assert len([p for p in s.problems() if "LEAD_MODEL_ID" in p]) == 1


def test_cards_and_stored_flags_show_the_overridden_reviewer_and_critic():
    reviewer, critic = "us.amazon.nova-lite-v1:0", "us.anthropic.claude-haiku"
    fake = DualFake()
    lead_steps = [
        tool_turn(PLAN, START, text="Plan."),
        tool_turn(("tu-gr", "get_worker_reports", {})),
        text_turn("The AUC is 0.91."),
        text_turn("The AUC is 0.91 (first answer)."),
        text_turn("Final: the AUC is 0.91."),
    ]
    service, *_ = build_team(
        lead_steps=lead_steps,
        fakes={
            CLAUDE: _worker("w1", [{"text": "AUC is 0.91", "call_ids": ["w1a"]}]),
            NOVA: _worker("w2", [{"text": "AUC is 0.91", "call_ids": ["w2a"]}]),
            DEFAULT: fake,
            reviewer: fake,
            critic: fake,
        },
        agent_model_id=DEFAULT,
        agent_team_critic=True,
        agent_reviewer_model_id=reviewer,
        agent_critic_model_id=critic,
    )
    sid = service.create_session(ALICE, "compare", mode="supervised").session_id
    card = pending_card(service, ALICE, sid)
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    card = pending_card(service, ALICE, sid)
    assert card.tool == "start_review"
    assert card.review["reviewer_model_id"] == reviewer and card.review["same_model"] is True
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    card = pending_card(service, ALICE, sid)
    assert card.tool == "start_critic"
    assert card.review["critic_model_id"] == critic and card.review["same_model"] is True
    service.decide_approval(ALICE, sid, card.approval_id, "approve", args_hash=card.args_hash)
    info = service.store.load(sid).session.team
    assert info.same_model is True and info.critic_same_model is True
    assert service.get_session(ALICE, sid).status is SessionStatus.COMPLETED
