"""TriggerService on fakes: create with undo at every step, pause, resume, update, delete, reconcile.

No AWS call. EventBridge and Step Functions are doubles that validate requests against botocore's
service models (``tests/support/fake_triggers.py``); the S3 store is in memory.
"""

import json
from datetime import UTC, datetime

import pytest

from backend.config import Settings
from backend.errors import (
    ConflictError,
    FeatureDisabledError,
    NotFoundError,
    UpstreamError,
    ValidationError,
)
from backend.orchestration.trigger_machine import build_trigger_machine
from backend.services.pipelines import PipelineService
from backend.services.triggers import APPROVAL_REQUIRED, TriggerService, rule_pattern
from ml_engine.contracts.pipeline import PipelineVersion, TriggerRecord, TriggerState
from ml_engine.io import read_model, write_model
from ml_engine.io.layout import PipelineLayout, TriggerLayout
from tests.support.fake_sagemaker import ClientError
from tests.support.fake_triggers import FakeEvents, FakeStepFunctions
from tests.support.in_memory_store import InMemoryObjectStore

ROOT = "s3://mlf-test-artifacts/ml-factory"
OWNER = "owner@example.com"
OTHER = "other@example.com"
NOW = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)
EVENTS_ROLE = "arn:aws:iam::123456789012:role/mlf-trigger-events"
MACHINE_ROLE = "arn:aws:iam::123456789012:role/mlf-trigger-machine"
DLQ = "arn:aws:sqs:us-east-1:123456789012:mlf-trigger-dlq"
SAGEMAKER_ROLE = "arn:aws:iam::123456789012:role/mlf-sagemaker-job"
IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/ml-factory-stage@sha256:" + "a" * 64
TID = "churn-daily"


def make_settings(**changes) -> Settings:
    fields = {
        "artifact_root": ROOT,
        "sagemaker_execution_role_arn": SAGEMAKER_ROLE,
        "stage_image_uri": IMAGE,
        "triggers_enabled": True,
        "trigger_events_role_arn": EVENTS_ROLE,
        "trigger_machine_role_arn": MACHINE_ROLE,
        "trigger_dlq_arn": DLQ,
    }
    return Settings(**{**fields, **changes})


def save_pipeline(store, owner=OWNER, name="churn", version=1) -> PipelineVersion:
    layout = PipelineLayout.for_version(ROOT, owner, name, version)
    pipeline = PipelineVersion(
        name=name,
        version=version,
        experiment_id="exp-abc123",
        model_name="xgboost",
        problem_type="binary_classification",
        target_column="churned",
        config_hash="c" * 64,
        snapshot_uri=layout.snapshot.base,
        created_at=NOW,
    )
    write_model(store, layout.record, pipeline)
    return pipeline


class Rig:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or make_settings()
        self.store = InMemoryObjectStore()
        self.log: list[tuple[str, str]] = []
        self.events = FakeEvents(self.log)
        self.sfn = FakeStepFunctions(self.log)
        save_pipeline(self.store, version=1)
        save_pipeline(self.store, version=2)
        save_pipeline(self.store, owner=OTHER, name="other-pipe", version=1)
        self.service = self.build(self.settings)

    def build(self, settings: Settings, store=None) -> TriggerService:
        pipelines = PipelineService(
            settings=settings, repository=None, store=store or self.store, analysis=None
        )
        return TriggerService(
            settings=settings,
            store=store or self.store,
            pipelines=pipelines,
            events=self.events,
            stepfunctions=self.sfn,
            clock=lambda: NOW,
        )

    def create(self, owner=OWNER, **changes):
        fields = {"name": "Daily churn", "pipeline_name": "churn", "trigger_id": TID}
        return self.service.create(owner, **{**fields, **changes})

    def record(self, trigger_id=TID):
        layout = TriggerLayout.for_trigger(ROOT, trigger_id)
        return read_model(self.store, layout.record, TriggerRecord)

    def aws_calls(self) -> int:
        return len(self.events.calls) + len(self.sfn.calls)

    def mutations(self) -> list[tuple[str, str]]:
        return [
            c
            for c in self.log
            if not c[1].startswith(("describe_", "list_"))  # reads only
        ]


@pytest.fixture
def rig() -> Rig:
    return Rig()


def boom(code="InternalFailure") -> ClientError:
    return ClientError(code, "scripted")


# --- create -------------------------------------------------------------------------------------


def test_create_builds_the_machine_the_rule_the_target_and_enables_last(rig):
    record = rig.create()

    assert [op for _, op in rig.log] == [
        "describe_rule",  # the name must be free before anything is created
        "list_state_machines",
        "create_state_machine",
        "put_rule",
        "put_targets",
        "enable_rule",
    ]
    assert record.state is TriggerState.ACTIVE
    assert record.machine_arn == rig.sfn.arn("mlf-churn-daily")
    assert record.rule_arn.endswith("rule/mlf-churn-daily")
    assert rig.record() == record
    assert record.pipeline_version == 2  # the latest, pinned at create time
    assert record.created_by == OWNER and record.file_format == "csv"
    assert rig.events.rules["mlf-churn-daily"]["State"] == "ENABLED"
    assert rig.events.ops("put_rule")[0]["State"] == "DISABLED"  # enabled only at the end


def test_the_machine_is_the_generated_definition_on_the_machine_role(rig):
    record = rig.create(pipeline_version=1)

    (call,) = rig.sfn.ops("create_state_machine")
    pipeline = rig.service._pipelines.get(OWNER, "churn", 1)
    assert json.loads(call["definition"]) == json.loads(
        json.dumps(build_trigger_machine(rig.settings, record, pipeline))
    )
    assert call["roleArn"] == MACHINE_ROLE and call["type"] == "STANDARD"
    assert call["name"] == "mlf-churn-daily"


def test_the_rule_is_anchored_to_the_bucket_the_root_prefix_the_folder_and_the_suffix(rig):
    rig.create()

    pattern = json.loads(rig.events.ops("put_rule")[0]["EventPattern"])
    assert pattern["source"] == ["aws.s3"] and pattern["detail-type"] == ["Object Created"]
    assert pattern["detail"]["bucket"]["name"] == ["mlf-test-artifacts"]
    assert pattern["detail"]["object"]["key"] == [
        {"wildcard": "ml-factory/triggers/churn-daily/incoming/*.csv"}
    ]
    assert rule_pattern(rig.settings, TID, None)["detail"]["object"]["key"] == [
        {"prefix": "ml-factory/triggers/churn-daily/incoming/"}
    ]
    bare = make_settings(artifact_root="s3://mlf-test-artifacts")
    assert rule_pattern(bare, TID, None)["detail"]["object"]["key"] == [
        {"prefix": "triggers/churn-daily/incoming/"}
    ]


def test_the_target_has_retry_dead_letter_queue_role_and_the_input_path(rig):
    rig.create()

    (call,) = rig.events.ops("put_targets")
    (target,) = call["Targets"]
    assert call["Rule"] == "mlf-churn-daily"
    assert target["Arn"] == rig.sfn.arn("mlf-churn-daily")
    assert target["RoleArn"] == EVENTS_ROLE
    assert target["DeadLetterConfig"] == {"Arn": DLQ}
    assert 0 < target["RetryPolicy"]["MaximumRetryAttempts"] <= 5
    assert target["InputPath"] == "$.detail" and "InputTransformer" not in target


def test_create_takes_the_caps_from_the_settings_and_the_request(rig):
    record = rig.create(caps={"files_per_day": 5})

    assert (record.caps.files_per_day, record.caps.max_file_mb) == (5, 500)


@pytest.mark.parametrize("step", ["create_state_machine", "put_rule", "put_targets", "enable_rule"])
def test_a_failure_at_any_create_step_undoes_everything_in_reverse(rig, step):
    fakes = rig.sfn if step == "create_state_machine" else rig.events
    fakes.fail[step] = boom()

    with pytest.raises(UpstreamError) as raised:
        rig.create()

    assert raised.value.details["left_over"] == []
    assert not rig.sfn.machines and not rig.events.rules and not rig.events.targets
    assert rig.record().state is TriggerState.FAILED
    done = [op for _, op in rig.log]
    undo = done[done.index(step) + 1 :]
    # The undo of a step is registered before its call (the call may have taken effect), so the
    # failed step is undone too; a resource that is not there is tolerated.
    expected_undo = {
        "create_state_machine": ["list_state_machines"],  # no ARN came back: look it up by name
        "put_rule": ["delete_rule", "delete_state_machine"],
        "put_targets": ["remove_targets", "delete_rule", "delete_state_machine"],
        "enable_rule": ["disable_rule", "remove_targets", "delete_rule", "delete_state_machine"],
    }[step]
    assert undo == expected_undo


def test_a_failure_writing_the_active_record_undoes_all_four_steps(rig):
    class Failing(InMemoryObjectStore):
        def write_bytes(self, uri, data):
            if uri.endswith("trigger.json") and b'"active"' in data:
                raise OSError("disk full")
            super().write_bytes(uri, data)

    failing = Failing()  # shares the data of the rig's store
    failing.__dict__.update(rig.store.__dict__)
    service = rig.build(rig.settings, store=failing)

    with pytest.raises(UpstreamError):
        service.create(OWNER, name="Daily churn", pipeline_name="churn", trigger_id=TID)

    assert not rig.sfn.machines and not rig.events.rules
    assert [op for _, op in rig.log][-4:] == [
        "disable_rule",
        "remove_targets",
        "delete_rule",
        "delete_state_machine",
    ]


def test_an_undo_step_that_fails_is_reported_and_the_others_still_run(rig):
    rig.events.fail["put_targets"] = boom()
    rig.events.fail["delete_rule"] = boom()

    with pytest.raises(UpstreamError) as raised:
        rig.create()

    assert raised.value.details["left_over"] == ["rule"]
    assert not rig.sfn.machines  # the machine was still deleted
    assert rig.record().state is TriggerState.FAILED


def test_an_undo_step_for_a_resource_that_is_already_gone_is_not_an_error(rig):
    rig.events.fail["put_targets"] = boom()
    rig.sfn.fail["delete_state_machine"] = ClientError("StateMachineDoesNotExist")

    with pytest.raises(UpstreamError) as raised:
        rig.create()

    assert raised.value.details["left_over"] == []


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"suffix": "csv"}, ValidationError),
        ({"suffix": None}, ValidationError),  # no suffix and no format
        ({"suffix": ".xyz"}, ValidationError),
        ({"trigger_id": "../x"}, ValidationError),
        ({"trigger_id": "ab"}, ValidationError),
        ({"name": "  "}, ValidationError),
        ({"caps": {"files_per_day": 0}}, ValidationError),
        ({"caps": {"max_file_mb": 99999}}, ValidationError),
        ({"caps": {"max_concurrent": 11}}, ValidationError),
        ({"pipeline_name": "nope"}, NotFoundError),
        ({"pipeline_name": "other-pipe"}, NotFoundError),  # another owner's pipeline
        ({"pipeline_name": "churn", "pipeline_version": 9}, NotFoundError),
    ],
)
def test_create_refuses_invalid_input_before_touching_aws(rig, changes, error):
    with pytest.raises(error):
        rig.create(**changes)

    assert rig.aws_calls() == 0
    assert not rig.store.list_uris(TriggerLayout.namespace_prefix(ROOT))


def test_a_format_without_a_suffix_is_allowed(rig):
    record = rig.create(suffix=None, file_format="parquet")

    assert record.suffix is None and record.file_format == "parquet"


def test_the_per_owner_limit_counts_every_trigger_of_that_owner(rig):
    for index in range(rig.settings.trigger_max_per_owner):
        rig.create(trigger_id=f"churn-{index}")

    with pytest.raises(ConflictError):
        rig.create(trigger_id="one-too-many")
    save_pipeline(rig.store, owner=OTHER, name="churn", version=1)
    assert rig.create(OTHER, trigger_id="theirs-1").created_by == OTHER


def test_an_existing_id_is_refused_even_for_another_owner(rig):
    rig.create()
    save_pipeline(rig.store, owner=OTHER, name="churn", version=1)

    with pytest.raises(ConflictError):
        rig.create(OTHER)

    assert len(rig.events.ops("put_rule")) == 1


def test_an_id_is_made_from_the_name_when_none_is_given(rig):
    record = rig.service.create(OWNER, name="Daily Churn Scoring!", pipeline_name="churn")

    assert record.trigger_id.startswith("daily-churn-scoring-") and len(record.trigger_id) <= 40


# --- the setting --------------------------------------------------------------------------------


def test_what_starts_spend_refuses_while_triggers_are_disabled():
    rig = Rig(make_settings(triggers_enabled=False))
    service = rig.service

    calls = [
        lambda: rig.create(),
        lambda: service.resume(OWNER, TID),
        lambda: service.update_version(OWNER, TID, 1),
    ]
    for call in calls:
        with pytest.raises(FeatureDisabledError):
            call()

    assert rig.aws_calls() == 0
    # Reads, pause and delete are not refused (tests/backend/test_trigger_fixes.py).
    assert service.list_triggers(OWNER) == [] and service.reconcile(OWNER) == []
    for call in (service.pause, service.delete, service.get):
        with pytest.raises(NotFoundError):
            call(OWNER, TID)
    assert rig.aws_calls() == 0


@pytest.mark.parametrize(
    "empty", ["trigger_events_role_arn", "trigger_machine_role_arn", "trigger_dlq_arn"]
)
def test_missing_arns_refuse_create(empty):
    rig = Rig(make_settings(**{empty: ""}))

    with pytest.raises(FeatureDisabledError, match=empty):
        rig.create()

    assert rig.aws_calls() == 0


# --- pause and resume ---------------------------------------------------------------------------


def test_pause_disables_the_rule_and_resume_enables_it_and_clears_failures(rig):
    rig.create()
    rig.service._save(rig.record(), consecutive_failures=2)

    paused = rig.service.pause(OWNER, TID)
    assert paused.state is TriggerState.PAUSED
    assert rig.events.rules["mlf-churn-daily"]["State"] == "DISABLED"
    resumed = rig.service.resume(OWNER, TID)

    assert resumed.state is TriggerState.ACTIVE and resumed.consecutive_failures == 0
    assert rig.events.rules["mlf-churn-daily"]["State"] == "ENABLED"
    assert rig.record() == resumed


def test_pause_and_resume_are_idempotent(rig):
    rig.create()
    rig.service.pause(OWNER, TID)
    before = len(rig.events.ops("disable_rule"))

    rig.service.pause(OWNER, TID)
    rig.service.resume(OWNER, TID)
    rig.service.resume(OWNER, TID)

    assert len(rig.events.ops("disable_rule")) == before
    assert len(rig.events.ops("enable_rule")) == 2  # the create and the first resume


def test_a_trigger_paused_for_failures_can_be_resumed(rig):
    rig.create()
    rig.service._save(rig.record(), state=TriggerState.PAUSED_FAILURES, consecutive_failures=3)

    assert rig.service.resume(OWNER, TID).consecutive_failures == 0


@pytest.mark.parametrize("state", [TriggerState.FAILED, TriggerState.CREATING])
def test_a_trigger_that_is_not_live_cannot_be_paused_or_resumed(rig, state):
    rig.create()
    rig.service._save(rig.record(), state=state)

    for call in (rig.service.pause, rig.service.resume):
        with pytest.raises(ConflictError):
            call(OWNER, TID)


def test_a_failing_pause_leaves_the_record_active(rig):
    rig.create()
    rig.events.fail["disable_rule"] = boom()

    with pytest.raises(UpstreamError):
        rig.service.pause(OWNER, TID)

    assert rig.record().state is TriggerState.ACTIVE


def test_only_pause_needs_no_approval():
    assert {"create", "resume", "update_version", "delete"} == APPROVAL_REQUIRED
    assert "pause" not in APPROVAL_REQUIRED


# --- update version -----------------------------------------------------------------------------


def test_update_version_swaps_the_machine_definition_and_keeps_the_previous_version(rig):
    rig.create(pipeline_version=1)

    updated = rig.service.update_version(OWNER, TID, 2)

    assert (updated.pipeline_version, updated.previous_version) == (2, 1)
    (call,) = rig.sfn.ops("update_state_machine")
    assert call["stateMachineArn"] == rig.sfn.arn("mlf-churn-daily")
    assert "churn@v2" in call["definition"] and "churn@v1" not in call["definition"]
    assert rig.record() == updated


def test_update_to_the_previous_version_is_the_one_step_rollback(rig):
    rig.create(pipeline_version=1)
    rig.service.update_version(OWNER, TID, 2)

    rolled = rig.service.update_version(OWNER, TID, rig.record().previous_version)

    assert (rolled.pipeline_version, rolled.previous_version) == (1, 2)
    assert "churn@v1" in rig.sfn.machines[rig.sfn.arn("mlf-churn-daily")]["definition"]


def test_update_refuses_the_same_version_an_unknown_one_and_a_trigger_not_live(rig):
    rig.create(pipeline_version=1)

    with pytest.raises(ConflictError):
        rig.service.update_version(OWNER, TID, 1)
    with pytest.raises(NotFoundError):
        rig.service.update_version(OWNER, TID, 7)
    rig.service._save(rig.record(), state=TriggerState.FAILED)
    with pytest.raises(ConflictError):
        rig.service.update_version(OWNER, TID, 2)

    assert not rig.sfn.ops("update_state_machine")


def test_a_failing_machine_update_leaves_the_record_unchanged(rig):
    rig.create(pipeline_version=1)
    before = rig.record()
    rig.sfn.fail["update_state_machine"] = boom()

    with pytest.raises(UpstreamError):
        rig.service.update_version(OWNER, TID, 2)

    assert rig.record() == before


# --- delete -------------------------------------------------------------------------------------


def test_delete_runs_in_order_and_keeps_runs(rig):
    rig.create()
    kept = TriggerLayout.for_trigger(ROOT, TID).run_input("h1")
    rig.store.write_bytes(kept, b"a,b\n1,2\n")
    rig.log.clear()

    rig.service.delete(OWNER, TID)

    assert [op for _, op in rig.log if not op.startswith(("list_", "describe_"))] == [
        "disable_rule",
        "remove_targets",
        "delete_state_machine",
        "delete_rule",
    ]
    assert not rig.sfn.machines and not rig.events.rules
    assert rig.store.exists(kept)
    assert not rig.store.exists(TriggerLayout.for_trigger(ROOT, TID).record)
    with pytest.raises(NotFoundError):
        rig.service.get(OWNER, TID)


def test_delete_stops_running_executions_only_when_asked(rig):
    rig.create()
    arn = rig.sfn.arn("mlf-churn-daily")
    rig.sfn.running[arn] = [
        f"arn:aws:states:us-east-1:123456789012:execution:mlf-churn-daily:e{i}" for i in (1, 2)
    ]
    other = Rig()
    other.create()
    other.sfn.running[arn] = list(rig.sfn.running[arn])

    other.service.delete(OWNER, TID)
    assert other.sfn.stopped == []

    rig.log.clear()
    rig.service.delete(OWNER, TID, stop_running=True)

    assert len(rig.sfn.stopped) == 2
    ops = [op for _, op in rig.log]
    assert ops.index("stop_execution") < ops.index("delete_state_machine")
    assert ops.index("disable_rule") < ops.index("stop_execution")


def test_a_failed_delete_can_be_repeated_to_finish(rig):
    rig.create()
    rig.events.fail["delete_rule"] = boom()

    with pytest.raises(UpstreamError):
        rig.service.delete(OWNER, TID)
    assert rig.record().state is TriggerState.DELETING
    assert not rig.sfn.machines  # the machine step already ran
    rig.events.fail.clear()
    rig.service.delete(OWNER, TID)

    assert not rig.events.rules
    with pytest.raises(NotFoundError):
        rig.service.get(OWNER, TID)


def test_delete_cleans_a_failed_create_whose_resources_are_gone(rig):
    rig.events.fail["put_rule"] = boom()
    with pytest.raises(UpstreamError):
        rig.create()
    rig.events.fail.clear()

    rig.service.delete(OWNER, TID)

    with pytest.raises(NotFoundError):
        rig.service.get(OWNER, TID)


# --- owner isolation ----------------------------------------------------------------------------


def test_another_owner_cannot_see_or_change_a_trigger(rig):
    rig.create()
    calls_before = rig.aws_calls()

    for call in (
        lambda: rig.service.get(OTHER, TID),
        lambda: rig.service.pause(OTHER, TID),
        lambda: rig.service.resume(OTHER, TID),
        lambda: rig.service.update_version(OTHER, TID, 1),
        lambda: rig.service.delete(OTHER, TID),
    ):
        with pytest.raises(NotFoundError):
            call()

    assert rig.aws_calls() == calls_before
    assert rig.service.list_triggers(OTHER) == []
    assert [t.trigger_id for t in rig.service.list_triggers(OWNER)] == [TID]
    assert rig.record().state is TriggerState.ACTIVE


@pytest.mark.parametrize("bad", ["", "..", "a/b", "churn-daily\n", "x" * 80])
def test_a_malformed_id_is_just_not_found(rig, bad):
    with pytest.raises(NotFoundError):
        rig.service.get(OWNER, bad)


# --- reconcile ----------------------------------------------------------------------------------


def kinds(findings) -> set[str]:
    return {f["kind"] for f in findings}


def test_reconcile_of_a_healthy_trigger_reports_nothing(rig):
    rig.create()

    assert rig.service.reconcile(OWNER) == []
    assert rig.service.reconcile() == []


def test_reconcile_reports_drift_and_changes_nothing(rig):
    rig.create()
    rig.events.rules["mlf-churn-daily"]["State"] = "DISABLED"  # someone paused it by hand
    rig.events.rules["mlf-churn-daily"]["EventPattern"] = json.dumps({"source": ["aws.s3"]})
    rig.events.targets["mlf-churn-daily"] = []
    del rig.sfn.machines[rig.sfn.arn("mlf-churn-daily")]
    rig.log.clear()

    findings = rig.service.reconcile(OWNER)

    assert kinds(findings) == {"rule_state", "rule_pattern", "rule_target", "machine_missing"}
    assert all(f["trigger_id"] == TID for f in findings)
    assert all(op.startswith(("describe_", "list_")) for _, op in rig.log)  # reads only


def test_reconcile_reports_a_missing_rule(rig):
    rig.create()
    del rig.events.rules["mlf-churn-daily"]

    assert "rule_missing" in kinds(rig.service.reconcile(OWNER))


def test_reconcile_reports_a_failed_record(rig):
    rig.events.fail["put_rule"] = boom()
    with pytest.raises(UpstreamError):
        rig.create()

    assert kinds(rig.service.reconcile(OWNER)) == {"record_state"}


def test_reconcile_reports_orphans_only_to_an_operator_and_deletes_nothing(rig):
    rig.create()
    rig.events.put_rule(Name="mlf-ghost", EventPattern="{}", State="ENABLED")
    rig.sfn.create_state_machine(
        name="mlf-ghost", definition="{}", roleArn=MACHINE_ROLE, type="STANDARD"
    )
    rig.events.put_rule(Name="not-ours", EventPattern="{}", State="ENABLED")
    rig.log.clear()

    mine = rig.service.reconcile(OWNER)
    everything = rig.service.reconcile()

    assert mine == []
    assert [(f["kind"], f["detail"]) for f in everything] == [
        ("orphan_rule", "mlf-ghost"),
        ("orphan_machine", "mlf-ghost"),
    ]
    assert "mlf-ghost" in rig.events.rules and rig.sfn.arn("mlf-ghost") in rig.sfn.machines
    assert not [op for _, op in rig.log if op.startswith(("delete_", "remove_", "disable_"))]


def test_reconcile_of_one_owner_ignores_the_triggers_of_another(rig):
    rig.create()
    save_pipeline(rig.store, owner=OTHER, name="churn", version=1)
    rig.create(OTHER, trigger_id="theirs-1")
    del rig.events.rules["mlf-theirs-1"]

    assert rig.service.reconcile(OWNER) == []
    assert kinds(rig.service.reconcile(OTHER)) == {"rule_missing"}
