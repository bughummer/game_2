"""Client-facing view of a session.

``build_view`` is a pure function of the session and ``after_seq``: the same
inputs always give an equal view (no clock, no I/O). The view never carries
dataset URIs, result-object URIs or signed URLs. Datasets appear by id only.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.agent.activity import ActivityView, build_activity
from ml_engine.contracts.agent import (
    ApprovalRequest,
    ApprovalStatus,
    AwaitedJob,
    CallState,
    FinalAnswer,
    Mode,
    Session,
    SessionCounters,
    SessionFailure,
    SessionLimits,
    SessionStatus,
    ToolClass,
    TranscriptEntry,
)

VIEW_SCHEMA_VERSION = "1.0"

_URI_RE = re.compile(r"\b(?:s3|s3a|s3n|https?|file)://[^\s\"'<>)]*", re.IGNORECASE)
_SIGNED_PARAM_RE = re.compile(
    r"(X-Amz-[A-Za-z-]+|AWSAccessKeyId|Signature|Expires|x-amz-[a-z-]+)=[^&\s\"']*"
)
_URI_KEYS = frozenset(
    {"uri", "url", "s3_uri", "presigned_url", "signed_url", "upload_url", "download_url"}
)
_PENDING = (ApprovalStatus.PENDING, ApprovalStatus.EDIT_PROPOSED)
#: A paid call that was started (its estimate was charged to the team).
_RAN = (
    CallState.EXECUTING,
    CallState.SUCCEEDED,
    CallState.FAILED,
    CallState.UNKNOWN_OUTCOME,
)


def _scrub_text(text: str) -> str:
    text = _URI_RE.sub("[uri removed]", text)
    return _SIGNED_PARAM_RE.sub("[redacted]", text)


def _scrub(value: Any) -> Any:
    """Drop URI-like keys and rewrite URI-like strings, recursively."""
    if isinstance(value, str):
        return _scrub_text(value)
    if isinstance(value, dict):
        return {
            k: _scrub(v)
            for k, v in value.items()
            if not (isinstance(k, str) and k.lower() in _URI_KEYS)
        }
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


class DatasetView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    filename: str
    file_format: str
    size_bytes: int
    row_count: int | None
    column_count: int


class ApprovalView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_id: str
    kind: str
    tool_call_id: str
    tool: str
    arguments: dict[str, Any]
    args_hash: str
    rationale: str
    estimate_usd: float | None
    estimate_basis: str | None
    status: str
    created_at: str
    expires_at: str
    edited_arguments: dict[str, Any] | None = None
    edited_hash: str | None = None
    review: dict[str, Any] | None = None


class LaneView(BaseModel):
    """One team member as the page shows it (slice 5 draws it; the data is built here)."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str
    role: str
    label: str
    model_id: str
    status: SessionStatus
    stage: str
    turns: int
    pending_approvals: list[ApprovalView] = Field(default_factory=list)
    last_seq: int
    report_summary: str | None = None
    #: Engine estimate of this member's own paid steps (never the model's number).
    spend_usd: float = 0.0


class ReviewView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: str
    same_model: bool
    verdicts: list[dict[str, Any]] = Field(default_factory=list)


class CriticView(BaseModel):
    """The critic panel (advisory). Rows come from the stored critique; numbers are marked."""

    model_config = ConfigDict(extra="forbid")

    state: str
    same_model: bool
    items: list[dict[str, Any]] = Field(default_factory=list)
    strongest_objection: str = ""
    would_change_pick: str = ""
    objection_unverified_numbers: list[str] = Field(default_factory=list)


class TeamView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lanes: list[LaneView]
    review: ReviewView
    #: Additive: the critic panel; ``state`` is ``none`` until a critic was started.
    critic: CriticView | None = None
    #: Additive: the plan critic (may hold the worker card); ``state`` is ``none`` before it ran.
    plan_critic: CriticView | None = None
    #: The whole team's estimated spend and its cap (one shared ledger).
    spend_usd: float = 0.0
    limit_usd: float = 0.0
    #: The team stopped working and the lead waits for the user: the page offers Continue.
    wake_pending: bool = False
    #: True only when the lead and every member are finished (completed, failed or cancelled).
    finished: bool = False


class SessionView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = VIEW_SCHEMA_VERSION
    session_id: str
    owner: str
    status: SessionStatus
    retriable: bool
    failure: SessionFailure | None
    mode: Mode
    autopilot_max_estimated_spend_usd: float | None
    goal: str
    plan: list[str] = Field(default_factory=list)
    limits: SessionLimits
    counters: SessionCounters
    pending_approvals: list[ApprovalView] = Field(default_factory=list)
    running_jobs: list[AwaitedJob] = Field(default_factory=list)
    jobs_ready: bool
    experiment_ids: list[str] = Field(default_factory=list)
    datasets: list[DatasetView] = Field(default_factory=list)
    client_action: dict[str, Any] | None = None
    transcript: list[TranscriptEntry] = Field(default_factory=list)
    last_seq: int
    final_answer: FinalAnswer | None = None
    created_at: str
    last_activity_at: str
    #: What the session is doing now and how far the workflow has come (``activity.py``).
    activity: ActivityView | None = None
    #: Steer entry seq -> the model turn that read it. A steer missing here is still queued.
    steers_taken: dict[int, int] = Field(default_factory=dict)
    #: Only for a lead with a team: its members and the review (additive).
    team: TeamView | None = None


def _approval_view(a: ApprovalRequest) -> ApprovalView:
    return ApprovalView(
        approval_id=a.approval_id,
        kind=a.kind,
        tool_call_id=a.tool_call_id,
        tool=a.tool,
        arguments=_scrub(a.arguments),
        args_hash=a.args_hash,
        rationale=_scrub_text(a.rationale),
        estimate_usd=a.estimate_usd,
        estimate_basis=a.estimate_basis,
        status=a.status.value,
        created_at=a.created_at.isoformat(),
        expires_at=a.expires_at.isoformat(),
        edited_arguments=(_scrub(a.edited_arguments) if a.edited_arguments is not None else None),
        edited_hash=a.edited_hash,
        review=_scrub(a.review) if a.review is not None else None,
    )


def _entry_view(e: TranscriptEntry) -> TranscriptEntry:
    return e.model_copy(
        update={
            "text": _scrub_text(e.text) if e.text is not None else None,
            "data": _scrub(e.data),
        }
    )


def build_view(session: Session, after_seq: int = 0) -> SessionView:
    """Build the client view; transcript holds entries with ``seq > after_seq``."""
    pending = [_approval_view(a) for a in session.approvals if a.status in _PENDING]
    running = [j for j in session.awaited_jobs if j.state == "running"]
    datasets = [
        DatasetView(
            dataset_id=d.dataset_id,
            filename=_scrub_text(d.filename),
            file_format=d.file_format,
            size_bytes=d.size_bytes,
            row_count=d.row_count,
            column_count=len(d.columns),
        )
        for d in session.datasets
    ]
    action = None
    if session.client_action is not None:
        ca = session.client_action
        action = {
            "action_id": ca.action_id,
            "kind": ca.kind,
            "file_id": ca.file_id,
            "approval_id": ca.approval_id,
            "status": ca.status,
        }
    return SessionView(
        session_id=session.session_id,
        owner=session.owner,
        status=session.status,
        retriable=session.retriable,
        failure=session.failure,
        mode=session.mode,
        autopilot_max_estimated_spend_usd=(
            session.autopilot.max_estimated_spend_usd if session.autopilot else None
        ),
        goal=_scrub_text(session.goal),
        plan=[s.text for s in session.plan.steps] if session.plan else [],
        limits=session.limits,
        counters=session.counters,
        pending_approvals=pending,
        running_jobs=running,
        jobs_ready=session.jobs_ready,
        experiment_ids=list(session.experiment_ids),
        datasets=datasets,
        client_action=action,
        transcript=[_entry_view(e) for e in session.transcript if e.seq > after_seq],
        last_seq=session.next_seq - 1,
        final_answer=session.final_answer,
        created_at=session.created_at.isoformat(),
        last_activity_at=session.last_activity_at.isoformat(),
        activity=_scrubbed_activity(session),
        steers_taken={
            e.seq: int(e.data["taken_turn"])
            for e in session.transcript
            if e.kind == "user_message" and isinstance(e.data.get("taken_turn"), int)
        },
    )


def build_team_view(
    lead: Session, members: list[Session], *, spend_usd: float | None = None
) -> TeamView | None:
    """The lanes of a lead's team. Pure: the members are read by the caller."""
    info = lead.team
    if info is None or info.role != "lead":
        return None
    lanes: list[LaneView] = []
    for member in [lead, *members]:
        team = member.team
        report = team.report if team is not None else None
        lanes.append(
            LaneView(
                agent_id=member.session_id,
                role=team.role if team is not None else "lead",
                label=_scrub_text(team.label) if team is not None else "Lead",
                model_id=team.model_id if team is not None else (member.model_id or ""),
                status=member.status,
                stage=_scrub_text(build_activity(member).phase),
                turns=member.counters.converse_turns,
                pending_approvals=[
                    _approval_view(a) for a in member.approvals if a.status in _PENDING
                ],
                last_seq=member.next_seq - 1,
                report_summary=_scrub_text(report.summary) if report is not None else None,
                spend_usd=round(
                    sum(
                        r.estimate_usd or 0.0
                        for r in member.tool_calls
                        if r.tool_class is ToolClass.COSTLY and r.state in _RAN
                    ),
                    4,
                ),
            )
        )
    done = (SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.CANCELLED)
    labels = {m.session_id: m.team.label for m in members if m.team is not None}
    claims = {
        (m.session_id, c.claim_id): c
        for m in members
        if m.team is not None and m.team.report is not None
        for c in m.team.report.claims
    }
    verdicts = [
        {
            **v.model_dump(mode="json"),
            "label": _scrub_text(labels.get(v.worker_id, "")),
            "text": _scrub_text(c.text) if (c := claims.get((v.worker_id, v.claim_id))) else "",
            # Numbers in the claim that no engine result of the worker contains (checked by code).
            "unverified_numbers": list(c.unverified_numbers) if c else [],
        }
        for v in info.verdicts
    ]
    return TeamView(
        spend_usd=(
            spend_usd
            if spend_usd is not None
            else max(m.counters.estimated_spend_usd for m in [lead, *members])
        ),
        limit_usd=lead.limits.max_estimated_spend_usd,
        wake_pending=info.wake_pending and lead.status is SessionStatus.WAITING_FOR_USER,
        finished=all(m.status in done for m in [lead, *members]),
        lanes=lanes,
        review=ReviewView(
            state=info.review_state,
            same_model=info.same_model,
            verdicts=verdicts,
        ),
        critic=_critic_view(info),
        plan_critic=_critic_view(info, plan=True),
    )


def _critic_view(info: Any, *, plan: bool = False) -> CriticView:
    c = info.plan_critique if plan else info.critique
    return CriticView(
        state=info.plan_critic_state if plan else info.critic_state,
        same_model=info.plan_critic_same_model if plan else info.critic_same_model,
        items=[
            {
                "item": i.item,
                "verdict": i.verdict,
                "note": _scrub_text(i.note),
                "evidence_call_id": i.evidence_call_id,
                "unverified_numbers": list(i.unverified_numbers),
            }
            for i in (c.items if c else [])
        ],
        strongest_objection=_scrub_text(c.strongest_objection) if c else "",
        would_change_pick=c.would_change_pick if c else "",
        objection_unverified_numbers=list(c.objection_unverified_numbers) if c else [],
    )


def _scrubbed_activity(session: Session) -> ActivityView:
    activity = build_activity(session)
    return activity.model_copy(update={"detail": _scrub_text(activity.detail)})
