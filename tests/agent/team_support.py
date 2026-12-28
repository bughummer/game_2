"""Helpers for the team tests: a team-enabled service with scripted clients per model id."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.agent.converse import ConverseMessage, TextBlock, ToolDefinition
from backend.agent.estimate import Estimate
from backend.agent.runner import InlineAgentRunner
from backend.agent.team import ConverseClientPool
from backend.agent.tools import ToolContext, ToolFlags, ToolOutput
from backend.agent.wiring import build_agent_service
from ml_engine.contracts.agent import ToolClass
from tests.agent.test_service import ALICE, PLAN, T0, _settings
from tests.support.agent_fakes import CountingStore, FakeClock
from tests.support.in_memory_store import InMemoryObjectStore
from tests.support.scripted_converse import (
    RecordedRequest,
    ScriptedFakeConverseClient,
    ScriptStep,
    tool_turn,
)

__all__ = ["ALICE", "PLAN", "T0", "RecordingRunner", "build_team"]

CLAUDE = "us.anthropic.claude-sonnet-5"
NOVA = "us.amazon.nova-pro-v1:0"
SECRET_URI = "s3://corp-bucket/private/rows.parquet"


class RecordingRunner:
    """A runner that only records kicks; tests drive ``loop.run`` themselves."""

    def __init__(self) -> None:
        self.kicked: list[str] = []

    def bind(self, loop: Any) -> None:  # the wiring binds the loop; this runner never runs it
        self.loop = loop

    def kick(self, session_id: str) -> None:
        self.kicked.append(session_id)


def default_verdict(worker_id: str, claim: dict, calls: list[str]) -> tuple[str, str | None]:
    """The first claim of every worker is supported by its first call; the others are not."""
    return ("supported", calls[0]) if claim["claim_id"] == "c1" else ("unsupported", None)


class ReviewerFake:
    """A reviewer model that reads the packet in its goal, reads each worker's first call, then
    submits verdicts chosen by ``verdict``. Records every request like the scripted fake."""

    def __init__(
        self,
        model_id: str = "reviewer-model",
        verdict: Callable[[str, dict, list[str]], tuple[str, str | None]] = default_verdict,
        read_evidence: bool = True,
    ) -> None:
        self.model_id = model_id
        self.verdict = verdict
        self.read_evidence = read_evidence
        self.requests: list[RecordedRequest] = []

    def converse(
        self,
        *,
        system: str,
        messages: list[ConverseMessage],
        tools: list[ToolDefinition],
        max_tokens: int,
    ):
        self.requests.append(RecordedRequest(system, tuple(messages), tuple(tools), max_tokens))
        goal = messages[0].blocks[0]
        assert isinstance(goal, TextBlock)
        body = json.loads(goal.text[goal.text.index("{") :])["untrusted_data"]["data"]
        workers = body["workers"]
        if len(self.requests) == 1 and self.read_evidence:
            calls = [
                (
                    f"rv{i}",
                    "get_review_evidence",
                    {"agent_id": w["agent_id"], "call_id": c["call_id"]},
                )
                for i, w in enumerate(workers)
                for c in w["calls"][:1]
            ]
            return tool_turn(*calls, model_id=self.model_id)
        verdicts = []
        for w in workers:
            first = w["calls"][0]["call_id"] if w["calls"] else None
            for claim in w["claims"]:
                kind, evidence = self.verdict(w["agent_id"], claim, [first] if first else [])
                verdicts.append(
                    {
                        "agent_id": w["agent_id"],
                        "claim_id": claim["claim_id"],
                        "verdict": kind,
                        "evidence_call_id": evidence,
                    }
                )
        return tool_turn(
            ("rv-submit", "submit_review", {"verdicts": verdicts}), model_id=self.model_id
        )


class _NumberArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "auc"


class _Estimator:
    def __init__(self, usd: float | None) -> None:
        self.usd = usd

    def estimate(self, tool, args, ctx, *, estimator=None):
        return Estimate(self.usd, "fixed", None, None)


def _get_number(ctx: ToolContext, args: _NumberArgs) -> ToolOutput:
    return ToolOutput(data={"metric": args.name, "value": 0.91, "note": f"see {SECRET_URI}"})


class _TrainArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tag: str = ""


def _train(ctx: ToolContext, args: _TrainArgs) -> ToolOutput:
    return ToolOutput(data={"started": True})


def build_team(
    *,
    lead_steps=(),
    fakes: dict[str, list] | None = None,
    runner: Any = None,
    estimate_usd: float | None = 2.0,
    team_models: str = f"{CLAUDE},{NOVA}",
    **overrides: Any,
):
    """Returns ``(service, objects, lead_fake, worker_fakes, runner)``.

    ``fakes`` maps a model id to its scripted steps; a member whose model id is empty uses the
    lead's client. Two test tools exist: ``get_number`` (Read, feeds the number ledger) and
    ``train_stub`` (Costly).
    """
    overrides.setdefault("agent_team_critic", False)  # the critic has its own tests
    objects = CountingStore(InMemoryObjectStore())
    lead = ScriptedFakeConverseClient(steps=[ScriptStep(t) for t in lead_steps])
    runner = runner if runner is not None else InlineAgentRunner()
    settings = _settings(
        agent_team_enabled=True,
        agent_team_model_ids=team_models,
        **overrides,
    )
    service = build_agent_service(
        settings,
        store=objects,
        converse_client=lead,
        runner=runner,
        clock=FakeClock(T0),
    )
    registry = service.loop._registry
    registry.register(
        "get_number",
        classes=[ToolClass.READ],
        description="Test read tool that returns a number.",
        input_model=_NumberArgs,
        handler=_get_number,
    )
    registry.register(
        "train_stub",
        classes=[ToolClass.COSTLY],
        description="Test costly tool.",
        input_model=_TrainArgs,
        handler=_train,
        flags=ToolFlags(ledger_source=False),
    )
    service.loop._estimator = _Estimator(estimate_usd)
    clients: dict[str, Any] = {
        mid: steps
        if hasattr(steps, "converse")
        else ScriptedFakeConverseClient(steps=[ScriptStep(t) for t in steps], model_id=mid)
        for mid, steps in (fakes or {}).items()
    }
    service.loop.clients = ConverseClientPool(lead, lambda mid: clients[mid])
    return service, objects, lead, clients, runner


def pending_card(service, who, session_id):
    """The one pending approval of the lead's view (``approval_id``, ``args_hash``)."""
    view = service.get_session(who, session_id)
    assert view.pending_approvals, f"no pending approval; status {view.status}"
    return view.pending_approvals[0]
