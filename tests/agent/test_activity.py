"""The session activity summary: current phase, when it began, and the workflow stages."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from backend.agent.activity import STAGES, build_activity
from backend.agent.view import build_view
from ml_engine.contracts.agent import (
    ApprovalRequest,
    ApprovalStatus,
    AwaitedJob,
    CallState,
    Lease,
    Session,
    SessionLimits,
    SessionStatus,
    ToolCallRecord,
    ToolClass,
    TranscriptEntry,
)

T0 = datetime(2026, 12, 25, 10, 0, tzinfo=UTC)


def _session(status: SessionStatus = SessionStatus.RUNNING, **extra) -> Session:
    return Session(
        session_id="s1",
        owner="alice",
        created_at=T0,
        updated_at=T0,
        last_activity_at=T0,
        status=status,
        limits=SessionLimits(
            max_converse_turns=10,
            max_tool_calls=20,
            max_costly_tool_calls=2,
            max_estimated_spend_usd=5.0,
            max_active_seconds=600,
            max_repeated_identical_calls=3,
        ),
        goal="predict churn",
        **extra,
    )


def _call(tool: str, state: CallState, *, minute: int = 1, call_id: str | None = None):
    return ToolCallRecord(
        tool_call_id=call_id or f"tc-{tool}",
        turn=1,
        tool=tool,
        arguments={},
        args_hash="h",
        tool_class=ToolClass.READ,
        state=state,
        started_at=T0 + timedelta(minutes=minute),
        finished_at=(T0 + timedelta(minutes=minute + 1)) if state is CallState.SUCCEEDED else None,
    )


def _stage_states(activity) -> dict[str, str]:
    return {s.name: s.state for s in activity.stages}


def test_a_running_session_without_a_lease_is_stalled_and_says_resume():
    activity = build_activity(_session())

    assert activity.phase == "stalled"
    assert "Resume" in activity.detail
    assert activity.stuck_after_seconds == 20
    assert all(s.state == "todo" for s in activity.stages)  # nothing done yet


def test_a_held_session_is_thinking_since_its_last_transcript_entry():
    later = T0 + timedelta(minutes=7)
    session = _session(
        lease=Lease(holder="runner", expires_at=T0 + timedelta(hours=1)),
        transcript=[TranscriptEntry(seq=1, at=later, kind="user_message", text="go")],
    )

    activity = build_activity(session)

    assert activity.phase == "thinking"
    assert activity.since == later.isoformat()
    assert activity.stuck_after_seconds == 180


def test_an_executing_tool_is_named_and_timed_from_its_start():
    session = _session(
        lease=Lease(holder="runner", expires_at=T0 + timedelta(hours=1)),
        tool_calls=[
            _call("list_datasets", CallState.SUCCEEDED, minute=1),
            _call("create_experiment", CallState.EXECUTING, minute=5),
        ],
    )

    activity = build_activity(session)

    assert activity.phase == "running_tool"
    assert "create_experiment" in activity.detail
    assert activity.since == (T0 + timedelta(minutes=5)).isoformat()
    states = _stage_states(activity)
    assert states["Data"] == "done"
    assert states["EDA"] == "current"
    assert states["Training"] == "todo"


def test_a_pending_approval_waits_for_the_user_and_never_counts_as_stuck():
    created = T0 + timedelta(minutes=3)
    session = _session(
        SessionStatus.WAITING_FOR_APPROVAL,
        tool_calls=[_call("start_training", CallState.AWAITING_APPROVAL, minute=3)],
        approvals=[
            ApprovalRequest(
                approval_id="ap-1",
                kind="tool",
                tool_call_id="tc-start_training",
                tool="start_training",
                arguments={},
                args_hash="h",
                rationale="r",
                estimate_usd=1.0,
                estimate_basis="b",
                status=ApprovalStatus.PENDING,
                created_at=created,
                expires_at=created + timedelta(minutes=15),
            )
        ],
    )

    activity = build_activity(session)

    assert activity.phase == "waiting_for_approval"
    assert "start_training" in activity.detail
    assert activity.since == created.isoformat()
    assert activity.stuck_after_seconds is None
    assert _stage_states(activity)["Training"] == "current"


def test_a_running_job_names_its_kind_and_marks_its_stage():
    session = _session(
        SessionStatus.WAITING_FOR_JOB,
        tool_calls=[
            _call("create_experiment", CallState.SUCCEEDED, minute=1),
            _call("start_training", CallState.SUCCEEDED, minute=4),
        ],
        awaited_jobs=[
            AwaitedJob(
                execution_id="exp-1.training.x",
                experiment_id="exp-1",
                tool_call_id="tc-start_training",
                kind="training",
            )
        ],
    )

    activity = build_activity(session)

    assert activity.phase == "waiting_for_job"
    assert "training" in activity.detail
    assert activity.since == (T0 + timedelta(minutes=5)).isoformat()  # when the call finished
    states = _stage_states(activity)
    assert (states["EDA"], states["Training"]) == ("done", "current")


def test_ended_jobs_ready_to_resume():
    session = _session(
        SessionStatus.WAITING_FOR_JOB,
        jobs_ready=True,
        awaited_jobs=[
            AwaitedJob(
                execution_id="e",
                experiment_id="exp-1",
                tool_call_id="tc",
                kind="eda",
                state="succeeded",
            )
        ],
    )

    assert build_activity(session).phase == "ready_to_resume"


def test_a_finished_session_has_no_stuck_limit_and_no_current_stage():
    session = _session(
        SessionStatus.COMPLETED,
        tool_calls=[_call("create_experiment", CallState.SUCCEEDED)],
    )

    activity = build_activity(session)

    assert activity.phase == "completed"
    assert activity.stuck_after_seconds is None
    assert "current" not in {s.state for s in activity.stages}
    assert _stage_states(activity)["EDA"] == "done"


def test_every_stage_is_listed_in_order_and_the_view_carries_the_activity():
    view = build_view(_session())

    assert [s.name for s in view.activity.stages] == [name for name, _ in STAGES]
    assert view.activity.phase == "stalled"


def test_every_registered_tool_belongs_to_a_stage_except_the_control_tools():
    from types import SimpleNamespace

    from backend.agent import catalogue

    staged = {tool for _, tools in STAGES for tool in tools}
    unstaged = set(catalogue.build_registry(SimpleNamespace()).names()) - staged
    control = {"submit_plan", "ask_user", "get_execution_status"}
    team = {  # live-team tools: the lead's team steps and the members' evidence and submissions
        "start_workers",
        "start_review",
        "start_critic",
        "start_plan_critic",
        "submit_report",
        "submit_review",
        "submit_critique",
        "get_worker_reports",
        "get_review_evidence",
        "get_critic_evidence",
    }
    assert unstaged == control | team
