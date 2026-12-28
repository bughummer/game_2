"""Team tools (slices 3-4): a lead starts workers and a reviewer; they report back.

These are agent-registry tools only; the MCP tool list and the REST surface do not change. Who may
use which tool is decided by ``TeamService.allows`` (the list the model sees and, again, at
execution), and the tools are hidden altogether when ``agent_team_enabled`` is false.

* Lead: ``start_workers`` and ``start_review`` (Mutating, an approval card in every mode), and
  ``get_worker_reports`` (Read).
* Worker: ``submit_report`` (control). Claims cite the worker's own successful calls.
* Reviewer: ``get_review_evidence`` (serves only the call ids of its packet) and ``submit_review``
  (control; a ``supported`` verdict needs evidence the reviewer actually read).
* Critic (advisory): ``start_critic`` (lead; the engine asks for it, a card in every mode),
  ``get_critic_evidence`` (serves only the call ids of its packet) and ``submit_critique``
  (control; every fixed checklist item once, evidence from the packet unless ``no_evidence``).
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend.agent import critic as critic_mod
from backend.agent.tools import ToolContext, ToolFlags, ToolOutput, ToolRegistry
from backend.errors import ValidationError
from ml_engine.contracts.agent import CallState, ToolClass

MAX_WORKER_ARGS = 4
MAX_CLAIMS = 8
MAX_VERDICTS = 40

Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorkerArg(_Args):
    label: Short = Field(description="Short name shown on the page, e.g. 'A: Claude'.")
    brief: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ] = Field(description="The task this worker does alone, in plain words.")
    model_family: Short | None = Field(
        default=None, description="Optional model family from the team's configured models."
    )


Statement = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class PlanArg(_Args):
    """The lead's plan in fixed fields. The plan critic reads it; an empty one is 'no evidence'."""

    goal: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    leakage: Statement | None = Field(
        default=None, description="How leakage is avoided or checked."
    )
    split: Statement | None = Field(default=None, description="Train, validation and test split.")
    metric: Statement | None = Field(default=None, description="The metric and why it fits.")
    baseline: Statement | None = Field(default=None, description="The baseline to compare with.")
    comparison: Statement | None = Field(
        default=None, description="Why the workers' results will be comparable."
    )


class StartWorkersArgs(_Args):
    workers: list[WorkerArg] = Field(min_length=2, max_length=MAX_WORKER_ARGS)
    plan: PlanArg | None = Field(
        default=None,
        description="Your plan in fixed fields (goal, leakage, split, metric, baseline, "
        "comparison). Leave a field out when the plan does not say.",
    )


class StartPlanCriticArgs(_Args):
    for_call_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]


class StartReviewArgs(_Args):
    pass


class GetWorkerReportsArgs(_Args):
    pass


class ClaimArg(_Args):
    claim_id: Short | None = None
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)] = (
        Field(description="One checkable statement.")
    )
    call_ids: list[Annotated[str, StringConstraints(min_length=1, max_length=128)]] = Field(
        min_length=1, max_length=8, description="Your own successful tool calls that show it."
    )


class SubmitReportArgs(_Args):
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    claims: list[ClaimArg] = Field(min_length=1, max_length=MAX_CLAIMS)


class EvidenceArgs(_Args):
    agent_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    call_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]


class VerdictArg(_Args):
    agent_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    claim_id: Short
    verdict: Literal["supported", "unsupported", "contradicted"]
    evidence_call_id: Annotated[str, StringConstraints(min_length=1, max_length=128)] | None = None


class SubmitReviewArgs(_Args):
    verdicts: list[VerdictArg] = Field(min_length=1, max_length=MAX_VERDICTS)


class StartCriticArgs(_Args):
    pass


class CriticEvidenceArgs(_Args):
    call_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]


class CritiqueItemArg(_Args):
    item: Literal[
        "leakage",
        "baseline",
        "split",
        "metric",
        "fair_comparison",
        "unverified_numbers",
        "leakage_risk",
        "baseline_planned",
    ]
    verdict: Literal["ok", "concern", "no_evidence"]
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)] = ""
    evidence_call_id: Annotated[str, StringConstraints(min_length=1, max_length=128)] | None = None


class SubmitCritiqueArgs(_Args):
    items: list[CritiqueItemArg] = Field(min_length=1, max_length=len(critic_mod.CHECKLIST))
    strongest_objection: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    would_change_pick: Literal["yes", "no", "unsure"]


def _team(ctx: ToolContext) -> Any:
    if ctx.team is None:
        raise ValidationError(
            "Teams are not enabled on this server.", {"setting": "ML_FACTORY_AGENT_TEAM_ENABLED"}
        )
    return ctx.team


def start_plan_critic(ctx: ToolContext, args: StartPlanCriticArgs) -> ToolOutput:
    return ToolOutput(data=_team(ctx).spawn_plan_critic(ctx.session, args.for_call_id))


def _specs(args: StartWorkersArgs) -> list[tuple[str, str, str | None]]:
    return [(w.label, w.brief, w.model_family) for w in args.workers]


# --- lead ----------------------------------------------------------------------------------


def start_workers(ctx: ToolContext, args: StartWorkersArgs) -> ToolOutput:
    members = _team(ctx).spawn_workers(ctx.session, _specs(args))
    return ToolOutput(
        data={
            "workers": members,
            "next": "The workers run in parallel. Call get_worker_reports; this session waits "
            "until they stop.",
        }
    )


def start_workers_view(ctx: ToolContext, args: StartWorkersArgs) -> dict[str, Any]:
    return _team(ctx).approval_preview(ctx.session, _specs(args))


def get_worker_reports(ctx: ToolContext, _args: GetWorkerReportsArgs) -> ToolOutput:
    return ToolOutput(data=_team(ctx).worker_reports(ctx.session))


def start_review(ctx: ToolContext, _args: StartReviewArgs) -> ToolOutput:
    return ToolOutput(data=_team(ctx).spawn_reviewer(ctx.session))


def start_review_view(ctx: ToolContext, _args: StartReviewArgs) -> dict[str, Any]:
    return _team(ctx).review_preview(ctx.session)


# --- worker --------------------------------------------------------------------------------


def submit_report(ctx: ToolContext, args: SubmitReportArgs) -> ToolOutput:
    team = _team(ctx)
    citable = team.citable_calls(ctx.session)
    claims: list[dict[str, Any]] = []
    used: set[str] = set()
    for index, claim in enumerate(args.claims, start=1):
        bad = [c for c in claim.call_ids if c not in citable]
        if bad:
            raise ValidationError(
                "A claim cites a call that is not one of your successful tool calls.",
                {"field": "claims", "call_ids": ",".join(bad[:5])},
            )
        claim_id = claim.claim_id or f"c{index}"
        if claim_id in used:
            raise ValidationError("Claim ids must be unique.", {"field": "claims"})
        used.add(claim_id)
        claims.append(
            {
                "claim_id": claim_id,
                "text": claim.text,
                "call_ids": list(dict.fromkeys(claim.call_ids)),
                "unverified_numbers": team.unverified_numbers(ctx.session, claim.text),
            }
        )
    return ToolOutput(data={"summary": args.summary, "claims": claims})


# --- reviewer ------------------------------------------------------------------------------


def get_review_evidence(ctx: ToolContext, args: EvidenceArgs) -> ToolOutput:
    _team(ctx)
    packet = ctx.session.team.packet if ctx.session.team is not None else {}
    call = (packet.get(args.agent_id) or {}).get("calls", {}).get(args.call_id)
    if call is None:
        raise ValidationError("That call is not in your review packet.", {"field": "call_id"})
    return ToolOutput(data={"tool": call["tool"], "result": call["view"]})


def submit_review(ctx: ToolContext, args: SubmitReviewArgs) -> ToolOutput:
    _team(ctx)
    s = ctx.session
    packet = s.team.packet if s.team is not None else {}
    expected = {(wid, c["claim_id"]) for wid, p in packet.items() for c in p["claims"]}
    given = [(v.agent_id, v.claim_id) for v in args.verdicts]
    unknown = sorted(set(given) - expected)
    if unknown or len(set(given)) != len(given):
        raise ValidationError(
            "Verdicts must name each claim of the packet once.", {"field": "verdicts"}
        )
    missing = sorted(expected - set(given))
    if missing:
        raise ValidationError(
            "Every claim needs a verdict.",
            {"field": "verdicts", "missing": ",".join(f"{w}:{c}" for w, c in missing[:10])},
        )
    own_calls = {
        (wid, c["claim_id"]): set(c["call_ids"]) for wid, pk in packet.items() for c in pk["claims"]
    }
    read = {
        (r.arguments.get("agent_id"), r.arguments.get("call_id"))
        for r in s.tool_calls
        if r.tool == "get_review_evidence" and r.state is CallState.SUCCEEDED
    }
    for v in args.verdicts:
        if v.verdict == "supported" and v.evidence_call_id is None:
            raise ValidationError(
                "A 'supported' verdict needs an evidence_call_id.", {"field": "verdicts"}
            )
        if (
            v.verdict == "supported"
            and v.evidence_call_id not in own_calls[(v.agent_id, v.claim_id)]
        ):
            raise ValidationError(
                "Evidence for 'supported' must be one of the calls that claim cites.",
                {"field": "evidence_call_id", "claim_id": v.claim_id},
            )
        if v.evidence_call_id is not None and (v.agent_id, v.evidence_call_id) not in read:
            raise ValidationError(
                "Evidence must be a call of the reviewed worker that you read with "
                "get_review_evidence.",
                {"field": "evidence_call_id", "claim_id": v.claim_id},
            )
    return ToolOutput(
        data={
            "verdicts": [
                {
                    "worker_id": v.agent_id,
                    "claim_id": v.claim_id,
                    "verdict": v.verdict,
                    "evidence_call_id": v.evidence_call_id,
                }
                for v in args.verdicts
            ]
        }
    )


# --- critic (advisory) ----------------------------------------------------------------------


def start_critic(ctx: ToolContext, _args: StartCriticArgs) -> ToolOutput:
    return ToolOutput(data=_team(ctx).spawn_critic(ctx.session))


def start_critic_view(ctx: ToolContext, _args: StartCriticArgs) -> dict[str, Any]:
    return _team(ctx).critic_preview(ctx.session)


def get_critic_evidence(ctx: ToolContext, args: CriticEvidenceArgs) -> ToolOutput:
    _team(ctx)
    packet = ctx.session.team.packet if ctx.session.team is not None else {}
    call = (packet.get("calls") or {}).get(args.call_id)
    if call is None:
        raise ValidationError("That call is not in your critic packet.", {"field": "call_id"})
    return ToolOutput(data={"tool": call["tool"], "result": call["view"]})


def submit_critique(ctx: ToolContext, args: SubmitCritiqueArgs) -> ToolOutput:
    team = _team(ctx)
    packet = ctx.session.team.packet if ctx.session.team is not None else {}
    stage = ctx.session.team.critic_stage if ctx.session.team is not None else "end"
    required = critic_mod.checklist_names(stage)
    allowed = critic_mod.item_call_ids(packet)
    names = [i.item for i in args.items]
    if len(set(names)) != len(names):
        raise ValidationError("Each checklist item must be answered once.", {"field": "items"})
    unknown = [n for n in names if n not in required]
    if unknown:
        raise ValidationError(
            "This checklist has no such item.", {"field": "items", "unknown": ",".join(unknown)}
        )
    missing = [n for n in required if n not in names]
    if missing:
        raise ValidationError(
            "Every checklist item needs an answer.",
            {"field": "items", "missing": ",".join(missing)},
        )
    for it in args.items:
        listed = allowed.get(it.item, set())
        if it.verdict == "no_evidence":
            if it.evidence_call_id is not None:
                raise ValidationError(
                    "A no_evidence answer takes no evidence_call_id.",
                    {"field": "evidence_call_id", "item": it.item},
                )
            continue
        if not listed:
            raise ValidationError(
                "The packet has no engine evidence for this item; answer no_evidence.",
                {"field": "verdict", "item": it.item},
            )
        if it.evidence_call_id is None or it.evidence_call_id not in listed:
            raise ValidationError(
                "An ok or concern answer needs an evidence_call_id the packet lists for that item.",
                {"field": "evidence_call_id", "item": it.item},
            )
    if stage == "plan":  # the plan has no engine numbers to check against
        marks: list[list[str]] = [[] for _ in range(len(args.items) + 1)]
    else:
        marks = team.critique_marks(
            ctx.session, [*(i.note for i in args.items), args.strongest_objection]
        )
    items = [
        {
            "item": it.item,
            "verdict": it.verdict,
            "note": it.note,
            "evidence_call_id": it.evidence_call_id,
            "unverified_numbers": marks[index],
        }
        for index, it in enumerate(args.items)
    ]
    order = {name: index for index, name in enumerate(required)}
    items.sort(key=lambda row: order[row["item"]])
    return ToolOutput(
        data={
            "critique": {
                "items": items,
                "strongest_objection": args.strongest_objection,
                "would_change_pick": args.would_change_pick,
                "objection_unverified_numbers": marks[-1],
            }
        }
    )


# --- registration --------------------------------------------------------------------------

_LEAD_START = ToolFlags(changes_config=True, team_start=True, ledger_source=False)
_CONTROL = ToolFlags(control=True, ledger_source=False)
_READ = ToolFlags(ledger_source=False)
_CONTROL_START = ToolFlags(ledger_source=False)  # runs without a card (no spend, advisory)


def register(registry: ToolRegistry, services: Any) -> None:
    del services  # handlers use ctx.team at call time
    registry.register(
        "start_workers",
        classes=[ToolClass.MUTATING],
        description=(
            "Start 2 to 3 worker agents that run in parallel, one task each (optionally one "
            "model family each). Needs the user's approval. Pass `plan` (goal, leakage, split, "
            "metric, baseline, comparison) when you have one. Then call get_worker_reports."
        ),
        input_model=StartWorkersArgs,
        handler=start_workers,
        flags=_LEAD_START,
        approval_view=start_workers_view,
    )
    registry.register(
        "get_worker_reports",
        classes=[ToolClass.READ],
        description=(
            "Status, summary and claims of every team member. If members still work, this "
            "session waits until they stop."
        ),
        input_model=GetWorkerReportsArgs,
        handler=get_worker_reports,
        flags=_READ,
    )
    registry.register(
        "start_review",
        classes=[ToolClass.MUTATING],
        description=(
            "Start the independent reviewer for the finished workers' claims. Needs approval. "
            "The final answer waits for its verdicts."
        ),
        input_model=StartReviewArgs,
        handler=start_review,
        flags=_LEAD_START,
        approval_view=start_review_view,
    )
    registry.register(
        "submit_report",
        classes=[ToolClass.READ],
        description=(
            "Worker only. End your task: a short summary and claims, each citing your own "
            "successful tool call ids."
        ),
        input_model=SubmitReportArgs,
        handler=submit_report,
        flags=_CONTROL,
    )
    registry.register(
        "get_review_evidence",
        classes=[ToolClass.READ],
        description=(
            "Reviewer only. Read the stored result of one call from your review packet, "
            "by agent_id and call_id."
        ),
        input_model=EvidenceArgs,
        handler=get_review_evidence,
        flags=_READ,
    )
    registry.register(
        "submit_review",
        classes=[ToolClass.READ],
        description=(
            "Reviewer only. One verdict per claim: supported (with an evidence call you read), "
            "unsupported or contradicted."
        ),
        input_model=SubmitReviewArgs,
        handler=submit_review,
        flags=_CONTROL,
    )
    registry.register(
        "start_critic",
        classes=[ToolClass.MUTATING],
        description=(
            "The engine starts the critic itself before your final answer; do not call this. "
            "The critic argues against your pick and is advisory only. Needs approval."
        ),
        input_model=StartCriticArgs,
        handler=start_critic,
        flags=_LEAD_START,
        approval_view=start_critic_view,
    )
    registry.register(
        "start_plan_critic",
        classes=[ToolClass.MUTATING],
        description=(
            "The engine starts the plan critic itself before the worker card; do not call this. "
            "It reads your start_workers plan. It cannot start, approve or change anything."
        ),
        input_model=StartPlanCriticArgs,
        handler=start_plan_critic,
        flags=_CONTROL_START,
    )
    registry.register(
        "get_critic_evidence",
        classes=[ToolClass.READ],
        description=(
            "Critic only. Read the stored result of one call listed in your packet, by call_id."
        ),
        input_model=CriticEvidenceArgs,
        handler=get_critic_evidence,
        flags=_READ,
    )
    registry.register(
        "submit_critique",
        classes=[ToolClass.READ],
        description=(
            "Critic only. One answer per checklist item (ok or concern with an evidence call "
            "from the packet, or no_evidence), then your strongest objection."
        ),
        input_model=SubmitCritiqueArgs,
        handler=submit_critique,
        flags=_CONTROL,
    )
