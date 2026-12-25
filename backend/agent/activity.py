"""What a session is doing right now, and how far along the ML workflow it is.

``build_activity`` is a pure function of the session (no clock, no I/O), like ``build_view``. The
client adds the clock: it shows how long the current phase has lasted (from ``since``) and warns
when that passes ``stuck_after_seconds``. ``since`` is the moment the current phase began, taken
from the session itself (a tool call's start, an approval's creation, the last transcript entry),
so the age is right even after a page reload.

Phases, in the order they are checked:

* ``completed`` / ``failed`` / ``cancelled``: the session has ended.
* ``uploading``: an approved upload is waiting for the browser to send the file.
* ``waiting_for_approval``: an approval card is open. Not stuck: it waits for the user.
* ``waiting_for_user``: the assistant asked a question.
* ``running_tool``: a tool call is executing (``detail`` names the tool).
* ``waiting_for_job``: SageMaker jobs are running (``detail`` names their kind).
* ``ready_to_resume``: the awaited jobs ended; the page resumes the assistant.
* ``thinking``: the assistant holds the session and is calling the model.
* ``stalled``: the status says running but nothing holds the session. This is the "stuck" case
  the user can fix with Resume.

``stages`` is the workflow, each ``done``, ``current`` or ``todo``, derived from which tools have
succeeded and which one is in progress. It never comes from the model's own text.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from ml_engine.contracts.agent import (
    ApprovalStatus,
    CallState,
    Session,
    SessionStatus,
)

ACTIVITY_SCHEMA_VERSION = "1.0"

#: The workflow, in order, and the tools that belong to each stage.
STAGES: tuple[tuple[str, frozenset[str]], ...] = (
    ("Data", frozenset({"list_datasets", "list_experiments", "request_local_upload"})),
    (
        "EDA",
        frozenset(
            {
                "create_experiment",
                "get_eda_summary",
                "get_experiment",
                "get_leakage_findings",
                "set_business_context",
                "get_business_context",
                "investigate_leakage",
                "get_leakage_investigation",
            }
        ),
    ),
    (
        "Features",
        frozenset(
            {
                "get_feature_review",
                "propose_features",
                "get_feature_proposals",
                "define_derived_features",
                "approve_features",
                "decide_features",
            }
        ),
    ),
    (
        "Training",
        frozenset(
            {
                "preflight_check",
                "start_training",
                "rerun_training",
                "get_training_status",
                "draft_free_form_script",
                "start_free_form_run",
                "get_free_form_run",
                "list_free_form_runs",
            }
        ),
    ),
    (
        "Evaluation",
        frozenset(
            {
                "get_comparison",
                "get_threshold_analysis",
                "list_model_versions",
                "start_validation",
                "get_validation",
                "start_holdout_evaluation",
                "get_holdout_evaluation",
                "start_ablation",
                "get_ablation",
                "compare_free_form",
                "interpret_results",
            }
        ),
    ),
    ("Report", frozenset({"generate_report", "get_report"})),
    (
        "Pipeline",
        frozenset(
            {"save_pipeline", "list_pipelines", "get_pipeline", "score_dataset", "get_scoring"}
        ),
    ),
)
_STAGE_OF = {tool: name for name, tools in STAGES for tool in tools}

#: How long a phase may last before the page calls it possibly stuck. ``None``: never, because
#: the session is waiting for the user, or has ended.
STUCK_AFTER_SECONDS: dict[str, int | None] = {
    "thinking": 180,
    "running_tool": 300,
    "uploading": 600,
    "waiting_for_job": 3 * 3600,
    "ready_to_resume": 60,
    # Just after Resume the runner may not have taken the session yet; give it a moment.
    "stalled": 20,
    "waiting_for_approval": None,
    "waiting_for_user": None,
    "completed": None,
    "failed": None,
    "cancelled": None,
}

_ENDED = {
    SessionStatus.COMPLETED: "completed",
    SessionStatus.FAILED: "failed",
    SessionStatus.CANCELLED: "cancelled",
}
_PENDING = (ApprovalStatus.PENDING, ApprovalStatus.EDIT_PROPOSED)


class StageView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    state: str  # done | current | todo


class ActivityView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = ACTIVITY_SCHEMA_VERSION
    phase: str
    detail: str
    #: When the current phase began (ISO 8601, UTC). The client measures the age from it.
    since: str
    #: After this many seconds in the phase, the page warns it may be stuck. None: never.
    stuck_after_seconds: int | None
    stages: list[StageView] = Field(default_factory=list)


def build_activity(session: Session) -> ActivityView:
    phase, detail, since, current_tool = _phase(session)
    return ActivityView(
        phase=phase,
        detail=detail,
        since=since.isoformat(),
        stuck_after_seconds=STUCK_AFTER_SECONDS.get(phase),
        stages=_stages(session, current_tool),
    )


def _phase(session: Session) -> tuple[str, str, datetime, str | None]:
    last = _last_change(session)
    if session.status in _ENDED:
        phase = _ENDED[session.status]
        detail = {
            "completed": "The assistant finished.",
            "failed": (session.failure.message if session.failure else "The session failed."),
            "cancelled": "The session was cancelled.",
        }[phase]
        return phase, detail, last, None

    action = session.client_action
    if action is not None and action.status == "ready":
        name = next(
            (f.name for f in session.local_files if f.file_id == action.file_id), "the file"
        )
        return "uploading", f"Waiting for the browser to upload {name}.", last, None

    pending = [a for a in session.approvals if a.status in _PENDING]
    if pending or session.status is SessionStatus.WAITING_FOR_APPROVAL:
        first = min(pending, key=lambda a: a.created_at) if pending else None
        tools = ", ".join(dict.fromkeys(a.tool for a in pending)) or "a step"
        return (
            "waiting_for_approval",
            f"Waiting for your approval: {tools}.",
            first.created_at if first else last,
            first.tool if first else None,
        )

    if session.status is SessionStatus.WAITING_FOR_USER:
        return "waiting_for_user", "The assistant asked you a question.", last, None

    executing = [c for c in session.tool_calls if c.state is CallState.EXECUTING and c.started_at]
    if executing:
        call = max(executing, key=lambda c: c.started_at)
        return "running_tool", f"Running {call.tool}.", call.started_at, call.tool

    running = [j for j in session.awaited_jobs if j.state == "running"]
    if running or session.status is SessionStatus.WAITING_FOR_JOB:
        if running:
            kinds = ", ".join(dict.fromkeys(j.kind for j in running))
            tool = _tool_of(session, running[-1].tool_call_id)
            since = _call_finished(session, running[-1].tool_call_id) or last
            noun = "job" if len(running) == 1 else "jobs"
            return (
                "waiting_for_job",
                f"Waiting for {len(running)} SageMaker {noun}: {kinds}.",
                since,
                tool,
            )
        if session.jobs_ready:
            return "ready_to_resume", "The jobs ended. Resuming the assistant.", last, None
        return "waiting_for_job", "Waiting for SageMaker jobs.", last, None

    if session.lease is not None:
        return "thinking", "The assistant is working.", last, None
    return (
        "stalled",
        "Nothing is running this session. Press Resume to continue.",
        last,
        None,
    )


def _stages(session: Session, current_tool: str | None) -> list[StageView]:
    done = {
        _STAGE_OF[c.tool]
        for c in session.tool_calls
        if c.state is CallState.SUCCEEDED and c.tool in _STAGE_OF
    }
    current = _STAGE_OF.get(current_tool or "")
    if current is None and session.status not in _ENDED:
        # Nothing named: the stage after the furthest one reached is where the work is.
        reached = [i for i, (name, _) in enumerate(STAGES) if name in done]
        nxt = (max(reached) + 1) if reached else 0
        current = STAGES[nxt][0] if nxt < len(STAGES) and _has_work(session) else None
    views = []
    for name, _ in STAGES:
        state = "current" if name == current else "done" if name in done else "todo"
        views.append(StageView(name=name, state=state))
    return views


def _has_work(session: Session) -> bool:
    """True once the assistant has done anything, so a brand-new session marks no stage."""
    return bool(session.tool_calls)


def _last_change(session: Session) -> datetime:
    if session.transcript:
        return max(e.at for e in session.transcript)
    return session.last_activity_at


def _tool_of(session: Session, tool_call_id: str) -> str | None:
    return next((c.tool for c in session.tool_calls if c.tool_call_id == tool_call_id), None)


def _call_finished(session: Session, tool_call_id: str) -> datetime | None:
    return next((c.finished_at for c in session.tool_calls if c.tool_call_id == tool_call_id), None)


__all__ = ["STAGES", "STUCK_AFTER_SECONDS", "ActivityView", "StageView", "build_activity"]
