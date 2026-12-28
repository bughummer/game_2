"""Tests for the fixes of the two trigger reviews (docs/trigger_fixes_report.md).

Offline. The machine is not run on AWS: a small walker follows its Choice and Pass states the way
the States Language defines them and stops at the first Task, Succeed or Fail state. EventBridge is
modelled by what ``InputPath`` does: it hands the selected part of the event to the target as JSON.
"""

import hashlib
import json
import re
from typing import Any

import pytest

from backend.errors import (
    ConflictError,
    FeatureDisabledError,
    NotFoundError,
    UpstreamError,
    ValidationError,
)
from backend.orchestration.trigger_machine import _match_literal, build_trigger_machine
from backend.services.pipelines import PipelineService
from backend.services.triggers import TriggerService
from ml_engine.contracts.pipeline import TriggerState
from ml_engine.io.layout import TriggerLayout
from tests.backend.test_trigger_machine import (
    _evaluate,
    lookup,
    make_pipeline,
    make_trigger,
    resolve,
    written_key,
)
from tests.backend.test_trigger_service import (
    IMAGE,
    NOW,
    OTHER,
    OWNER,
    ROOT,
    TID,
    Rig,
    boom,
    kinds,
    make_settings,
    save_pipeline,
)
from tests.support.fake_sagemaker import ClientError
from tests.support.in_memory_store import InMemoryObjectStore

BUCKET = "mlf-test-artifacts"
INCOMING = f"ml-factory/triggers/{TID}/incoming/"
RULE = f"mlf-{TID}"


@pytest.fixture
def rig() -> Rig:
    return Rig()


# --- a walker for the Choice and Pass states ----------------------------------------------------


def _string_matches(pattern: str, text: str) -> bool:
    """``StringMatches``: ``*`` is the wildcard, a backslash makes the next character literal."""
    parts = re.findall(r"\\.|.", pattern, re.S)
    regex = "".join(".*" if part == "*" else re.escape(part[-1]) for part in parts)
    return re.fullmatch(regex, text, re.S) is not None


def _holds(rule: dict, data: dict) -> bool:
    if "And" in rule:
        return all(_holds(item, data) for item in rule["And"])
    try:
        value, present = lookup(rule["Variable"], data), True
    except (KeyError, TypeError):
        value, present = None, False
    if "IsPresent" in rule:
        return present is rule["IsPresent"]
    assert present, f"the machine would fail on a missing variable: {rule}"
    if "IsString" in rule:
        return isinstance(value, str) is rule["IsString"]
    if "StringEquals" in rule:
        return value == rule["StringEquals"]
    if "StringMatches" in rule:
        return isinstance(value, str) and _string_matches(rule["StringMatches"], value)
    raise AssertionError(f"unknown rule {rule}")


def run(machine: dict, data: dict, start: str | None = None) -> tuple[str, dict]:
    """Follow Choice and Pass states from ``start``; stop at the first other state."""
    name = start or machine["StartAt"]
    while True:
        state = machine["States"][name]
        if state["Type"] == "Choice":
            name = next((c["Next"] for c in state["Choices"] if _holds(c, data)), state["Default"])
        elif state["Type"] == "Pass":
            result = (
                resolve(state["Parameters"], data) if "Parameters" in state else state["Result"]
            )
            data = {**data, state["ResultPath"][2:]: result} if "ResultPath" in state else result
            name = state["Next"]
        else:
            return name, data


def s3_event(key: Any, bucket: str = BUCKET, etag: str = "e1", **object_fields: Any) -> dict:
    """An S3 "Object Created" event as EventBridge delivers it to a rule."""
    return {
        "version": "0",
        "source": "aws.s3",
        "detail-type": "Object Created",
        "detail": {
            "version": "0",
            "bucket": {"name": bucket},
            "object": {"key": key, "size": 10, "etag": etag, "sequencer": "0A", **object_fields},
            "reason": "PutObject",
        },
    }


def deliver(rig: Rig, event: dict) -> dict:
    """What the machine gets: the part of the event the target's ``InputPath`` selects, as JSON."""
    (target,) = rig.events.targets[RULE]
    assert "InputTransformer" not in target
    return json.loads(json.dumps(lookup(target["InputPath"], event)))


def machine_of(rig: Rig) -> dict:
    return json.loads(rig.sfn.ops("create_state_machine")[0]["definition"])


# --- M1: the key, bucket and etag reach the machine unescaped ------------------------------------

HOSTILE_KEYS = [
    'quote".csv',
    "back\\slash.csv",
    'a","bucket":"other-bucket","key":"pipelines/secret.csv',
    '"}],"x":[{"y":".csv',
    "sp ace+%41?versionId=1.csv",
    "it's{}.csv",
    "\u00fcn\u00ef\n.csv",
]


def test_the_target_passes_the_event_detail_and_uses_no_input_template(rig):
    rig.create()

    (target,) = rig.events.targets[RULE]
    assert target["InputPath"] == "$.detail"
    assert "InputTransformer" not in target


@pytest.mark.parametrize("name", HOSTILE_KEYS)
def test_a_hostile_key_reaches_the_machine_as_the_same_string(rig, name):
    rig.create()
    key = INCOMING + name

    stopped_at, data = run(machine_of(rig), deliver(rig, s3_event(key, etag='e"1')))

    assert stopped_at == "ClaimHead"  # the first S3 call, after the guard
    assert set(data) == {"bucket", "key", "etag", "hash", "claim"}  # the shape did not change
    assert (data["bucket"], data["key"], data["etag"]) == (BUCKET, key, 'e"1')
    assert data["claim"] == {"hash": data["hash"], "key": key, "etag": 'e"1'}
    assert data["hash"] == hashlib.md5(f'{BUCKET}|{key}|e"1|'.encode()).hexdigest()


@pytest.mark.parametrize(
    ("bucket", "key"),
    [
        ("other-bucket", INCOMING + "a.csv"),
        (BUCKET, "ml-factory/triggers/other-one/incoming/a.csv"),  # another trigger
        (BUCKET, f"ml-factory/triggers/{TID}-2/incoming/a.csv"),  # an id that starts the same
        (BUCKET, f"ml-factory/triggers/{TID}/runs/h/input.csv"),
        (BUCKET, f"ml-factory/triggers/{TID}/seen/a.csv"),
        (BUCKET, f"triggers/{TID}/incoming/a.csv"),  # outside the root key
        (BUCKET, f"x/{INCOMING}a.csv"),
        (BUCKET, "ml-factory/pipelines/owner/churn/v1/snapshot/model.csv"),
        (BUCKET, INCOMING + "a.txt"),  # the suffix is checked by the machine too
        (BUCKET, None),
    ],
)
def test_an_event_for_another_bucket_or_key_ends_before_any_s3_call(rig, bucket, key):
    rig.create()
    machine = machine_of(rig)

    stopped_at, _ = run(machine, deliver(rig, s3_event(key, bucket=bucket)))

    assert stopped_at == "NotForThisTrigger"
    assert machine["States"][stopped_at]["Type"] == "Fail"


@pytest.mark.parametrize("missing", ["key", "etag"])
def test_an_event_without_a_key_or_an_etag_is_refused(rig, missing):
    rig.create()
    event = s3_event(INCOMING + "a.csv")
    del event["detail"]["object"][missing]

    assert run(machine_of(rig), deliver(rig, event))[0] == "NotForThisTrigger"
    assert run(machine_of(rig), {})[0] == "NotForThisTrigger"


def test_a_trigger_without_a_suffix_takes_any_file_in_its_own_folder_only(rig):
    rig.create(suffix=None, file_format="parquet")
    machine = machine_of(rig)

    assert run(machine, deliver(rig, s3_event(INCOMING + "part-0")))[0] == "ClaimHead"
    outside = s3_event(f"ml-factory/triggers/{TID}/runs/h/input")
    assert run(machine, deliver(rig, outside))[0] == "NotForThisTrigger"


def test_no_s3_call_takes_its_bucket_from_the_input(rig):
    rig.create()
    states = machine_of(rig)["States"]

    tasks = [s for s in states.values() if ":aws-sdk:s3:" in s.get("Resource", "")]
    assert len(tasks) == 9
    for state in tasks:
        arguments = state.get("Parameters") or state["Arguments"]
        assert arguments["Bucket"] == BUCKET and "Bucket.$" not in arguments
    assert states["CheckSize"]["Parameters"]["Key.$"] == "$.key"


def test_the_copy_source_is_the_artifact_bucket_and_the_url_encoded_key(rig):
    """Pins the expression. It is not evaluated: no JSONata engine runs offline."""
    rig.create()
    copy = machine_of(rig)["States"]["CopyInput"]

    assert copy["QueryLanguage"] == "JSONata"
    assert copy["Arguments"]["CopySource"] == (
        "{% \"mlf-test-artifacts/\" & $join($map($split($states.input.key, '/'), "
        "function($part) { $encodeUrlComponent($part) }), '/') %}"
    )
    assert copy["Arguments"]["CopySourceIfMatch"] == "{% $states.input.etag %}"
    assert copy["Output"] == "{% $states.input %}"  # the next states still read $.key, $.hash
    assert copy["Catch"][0]["Next"] == "MarkRelease" and "error" in copy["Catch"][0]["Output"]


@pytest.mark.parametrize(
    ("fields", "version"), [({}, ""), ({"version-id": "v7"}, "v7"), ({"version-id": None}, "")]
)
def test_the_version_id_is_optional_and_part_of_the_hash(rig, fields, version):
    rig.create()
    key = INCOMING + "a.csv"

    stopped_at, data = run(machine_of(rig), deliver(rig, s3_event(key, **fields)))

    assert stopped_at == "ClaimHead"
    assert data["hash"] == hashlib.md5(f"{BUCKET}|{key}|e1|{version}".encode()).hexdigest()


def test_a_star_or_backslash_in_the_root_key_is_literal_in_the_guard():
    pattern = _match_literal("we*ird\\root/") + "*"

    assert pattern == "we\\*ird\\\\root/*"
    assert _string_matches(pattern, "we*ird\\root/a.csv")
    assert not _string_matches(pattern, "weXird\\root/a.csv")


# --- the claim fails closed (Fable S5, baseline S1 and S9) --------------------------------------

S3_ERROR = "Access Denied (Service: S3, Status Code: {}, Request ID: X)"


def test_only_a_missing_marker_lets_the_head_check_claim_the_file(settings):
    machine = build_trigger_machine(settings, make_trigger(), make_pipeline())
    first, generic, rest = machine["States"]["ClaimHead"]["Catch"]
    data = {"hash": "h", "key": "k"}

    assert first == {
        "ErrorEquals": ["S3.NoSuchKeyException"],
        "Next": "ClaimPut",
        "ResultPath": None,
    }
    assert generic["ErrorEquals"] == ["S3.S3Exception"] and generic["Next"] == "ClaimError"
    assert rest["ErrorEquals"] == ["States.ALL"] and rest["Next"] == "FailDetail"
    for status, expected in (("404", "ClaimPut"), ("403", "WriteFailed"), ("500", "WriteFailed")):
        error = {"Error": "S3.S3Exception", "Cause": S3_ERROR.format(status)}
        assert run(machine, {**data, "error": error}, "ClaimError")[0] == expected, status


def test_only_a_failed_precondition_makes_the_conditional_claim_a_duplicate(settings):
    machine = build_trigger_machine(
        settings, make_trigger(), make_pipeline(), conditional_claim=True
    )
    generic, rest = machine["States"]["ClaimPut"]["Catch"]
    data = {"hash": "h", "key": "k"}

    assert generic["ErrorEquals"] == ["S3.S3Exception"] and generic["Next"] == "ClaimError"
    assert rest["Next"] == "FailDetail"
    for status, expected in (
        ("412", "AlreadySeen"),
        ("403", "WriteFailed"),
        ("404", "WriteFailed"),
    ):
        error = {"Error": "S3.S3Exception", "Cause": S3_ERROR.format(status)}
        assert run(machine, {**data, "error": error}, "ClaimError")[0] == expected, status


def test_a_job_name_that_is_in_use_ends_as_a_duplicate_not_as_a_failure(settings):
    score = build_trigger_machine(settings, make_trigger(), make_pipeline())["States"]["Score"]

    assert score["Catch"][0] == {
        "ErrorEquals": ["SageMaker.ResourceInUseException"],
        "Next": "AlreadySeen",
        "ResultPath": None,
    }


# --- a failed file can be uploaded again (Fable S7, baseline S2) --------------------------------


def test_a_failure_after_the_claim_and_before_the_job_gives_the_claim_back(settings):
    machine = build_trigger_machine(settings, make_trigger(), make_pipeline())
    states = machine["States"]
    data = {"hash": "h1", "key": "k", "error": {"Error": "x", "Cause": "y"}}

    for name in ("CheckSize", "PutRejected", "CopyInput", "PutRequest"):
        assert [c["Next"] for c in states[name]["Catch"]] == ["MarkRelease"], name
    stopped_at, failed = run(machine, data, "MarkRelease")
    assert stopped_at == "WriteFailed" and failed["fail"]["hash"] == "h1"
    assert states["WriteFailed"]["Next"] == "AfterFailed"
    assert {c["Next"] for c in states["WriteFailed"]["Catch"]} == {"AfterFailed"}
    assert run(machine, failed, "AfterFailed")[0] == "ReleaseClaim"
    release = states["ReleaseClaim"]
    assert release["Resource"].endswith(":s3:deleteObject") and release["Next"] == "EmitFailed"
    assert _evaluate(release["Parameters"]["Key.$"], failed) == written_key(
        states["ClaimPut"], failed
    )


def test_a_failure_of_the_claim_or_of_the_job_keeps_the_claim(settings):
    machine = build_trigger_machine(settings, make_trigger(), make_pipeline())
    states = machine["States"]
    data = {"hash": "h1", "key": "k", "error": {"Error": "x", "Cause": "y"}}

    for name in ("ClaimHead", "ClaimPut", "Score"):
        assert states[name]["Catch"][-1]["Next"] == "FailDetail", name
    stopped_at, failed = run(machine, data, "FailDetail")
    assert stopped_at == "WriteFailed"
    assert run(machine, failed, "AfterFailed")[0] == "EmitFailed"


def test_a_rejected_file_keeps_no_claim(settings):
    states = build_trigger_machine(settings, make_trigger(), make_pipeline())["States"]
    release = states["ReleaseRejected"]

    assert states["PutRejected"]["Next"] == "ReleaseRejected"
    assert release["Resource"].endswith(":s3:deleteObject") and release["Next"] == "Rejected"
    assert release["Parameters"]["Key.$"] == states["ClaimPut"]["Parameters"]["Key.$"]


# --- encryption settings on the machine's writes (Fable S6) -------------------------------------


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, {"ServerSideEncryption": "AES256"}),
        (
            {"s3_sse": "aws:kms", "s3_kms_key_id": "key-1"},
            {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "key-1"},
        ),
    ],
)
def test_every_write_of_the_machine_sends_the_encryption_settings(settings, changes, expected):
    configured = settings.model_copy(update=changes)
    states = build_trigger_machine(configured, make_trigger(), make_pipeline())["States"]

    writes = ["ClaimPut", "PutRejected", "CopyInput", "PutRequest", "WriteFailed"]
    for name, state in states.items():
        arguments = state.get("Parameters") or state.get("Arguments") or {}
        sent = {k: v for k, v in arguments.items() if k in {"ServerSideEncryption", "SSEKMSKeyId"}}
        assert sent == (expected if name in writes else {}), name


# --- the job image (Fable S1) -------------------------------------------------------------------


def test_the_generator_refuses_to_build_a_machine_without_an_image(settings):
    no_image = settings.model_copy(update={"stage_image_uri": ""})

    with pytest.raises(ValueError, match="image"):
        build_trigger_machine(no_image, make_trigger(), make_pipeline(training_image_uri=None))
    built = build_trigger_machine(
        no_image, make_trigger(), make_pipeline(training_image_uri=None), image_uri="stock"
    )
    assert built["States"]["Score"]["Parameters"]["AppSpecification"]["ImageUri"] == "stock"


def service_with_resolver(rig: Rig, resolver) -> TriggerService:
    settings = make_settings(stage_image_uri="")
    pipelines = PipelineService(settings=settings, repository=None, store=rig.store, analysis=None)
    return TriggerService(
        settings=settings,
        store=rig.store,
        pipelines=pipelines,
        events=rig.events,
        stepfunctions=rig.sfn,
        clock=lambda: NOW,
        image_resolver=resolver,
    )


def test_create_uses_the_image_manual_scoring_would_use(rig):
    service = service_with_resolver(rig, lambda settings: "stock-image")

    service.create(OWNER, name="Daily churn", pipeline_name="churn", trigger_id=TID)

    score = machine_of(rig)["States"]["Score"]
    assert score["Parameters"]["AppSpecification"]["ImageUri"] == "stock-image"


@pytest.mark.parametrize("answer", ["", RuntimeError("no SDK")])
def test_create_refuses_a_trigger_with_no_job_image(rig, answer):
    def resolver(settings):
        if isinstance(answer, Exception):
            raise answer
        return answer

    service = service_with_resolver(rig, resolver)

    with pytest.raises(ValidationError, match="image"):
        service.create(OWNER, name="Daily churn", pipeline_name="churn", trigger_id=TID)

    assert rig.aws_calls() == 0
    assert not rig.store.list_uris(TriggerLayout.namespace_prefix(ROOT))


# --- file formats (Fable S2) --------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"suffix": ".xlsx"},
        {"suffix": ".json"},
        {"suffix": ".csv.gz"},
        {"suffix": ".CSV.GZ"},
        {"suffix": ".gz", "file_format": "csv"},
        {"file_format": "bogus"},
        {"suffix": None, "file_format": "xlsx"},
    ],
)
def test_create_refuses_a_format_the_scoring_job_cannot_read(rig, changes):
    with pytest.raises(ValidationError):
        rig.create(**changes)

    assert rig.aws_calls() == 0


@pytest.mark.parametrize(("suffix", "expected"), [(".tsv", "tsv"), (".pq", "parquet")])
def test_create_accepts_the_formats_the_scoring_job_reads(rig, suffix, expected):
    assert rig.create(suffix=suffix).file_format == expected


# --- the switch (Fable S3, baseline S10) --------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [{"triggers_enabled": False}, {"trigger_dlq_arn": ""}, {"trigger_events_role_arn": ""}],
)
def test_a_running_trigger_can_be_read_paused_and_deleted_while_triggers_are_off(rig, changes):
    rig.create()
    off = rig.build(make_settings(**changes))

    for call in (
        lambda: off.create(OWNER, name="n", pipeline_name="churn", trigger_id="second-one"),
        lambda: off.resume(OWNER, TID),
        lambda: off.update_version(OWNER, TID, 1),
    ):
        with pytest.raises(FeatureDisabledError):
            call()
    assert off.get(OWNER, TID).state is TriggerState.ACTIVE
    assert [t.trigger_id for t in off.list_triggers(OWNER)] == [TID]
    # An emptied role or queue setting shows up as drift of the target; nothing is refused.
    assert kinds(off.reconcile(OWNER)) <= {"rule_target_settings"}

    assert off.pause(OWNER, TID).state is TriggerState.PAUSED
    assert rig.events.rules[RULE]["State"] == "DISABLED"
    off.delete(OWNER, TID)

    assert not rig.events.rules and not rig.sfn.machines
    with pytest.raises(NotFoundError):
        off.get(OWNER, TID)


# --- one record that no longer validates (Fable S4, baseline S4) --------------------------------


def break_record(rig: Rig, trigger_id: str, data: bytes | None = None) -> None:
    """Make a stored record unreadable: an output prefix the current rules refuse, or raw bytes."""
    uri = TriggerLayout.for_trigger(ROOT, trigger_id).record
    if data is None:
        document = json.loads(rig.store.read_bytes(uri))
        document["output_prefix"] = f"triggers/{trigger_id}/runs/"
        data = json.dumps(document).encode()
    rig.store.write_bytes(uri, data)


def test_a_record_that_no_longer_validates_does_not_break_the_other_triggers(rig):
    rig.create()
    rig.create(trigger_id="old-one")
    save_pipeline(rig.store, owner=OTHER, name="churn", version=1)
    break_record(rig, "old-one")

    assert [t.trigger_id for t in rig.service.list_triggers(OWNER)] == [TID]
    assert rig.service.list_triggers(OTHER) == []
    assert rig.create(OTHER, trigger_id="theirs-1").state is TriggerState.ACTIVE
    assert rig.create(trigger_id="new-one").state is TriggerState.ACTIVE
    mine = rig.service.reconcile(OWNER)
    assert [(f["trigger_id"], f["kind"]) for f in mine] == [("old-one", "record_unreadable")]
    assert rig.service.reconcile(OTHER) == []
    everything = rig.service.reconcile()
    assert [(f["trigger_id"], f["kind"]) for f in everything] == [("old-one", "record_unreadable")]


def test_the_owner_can_delete_a_record_that_no_longer_validates(rig):
    rig.create(trigger_id="old-one")
    break_record(rig, "old-one")

    with pytest.raises(ConflictError, match="delete"):
        rig.service.get(OWNER, "old-one")
    for call in (rig.service.get, rig.service.delete):
        with pytest.raises(NotFoundError):  # another owner learns nothing
            call(OTHER, "old-one")
    assert "mlf-old-one" in rig.events.rules
    rig.service.delete(OWNER, "old-one")

    assert not rig.events.rules and not rig.sfn.machines
    assert not rig.store.exists(TriggerLayout.for_trigger(ROOT, "old-one").record)


def test_a_record_that_is_not_json_is_reported_to_the_operator_only(rig):
    rig.create(trigger_id="old-one")
    break_record(rig, "old-one", b"not json")

    assert rig.service.list_triggers(OWNER) == [] and rig.service.reconcile(OWNER) == []
    with pytest.raises(NotFoundError):
        rig.service.get(OWNER, "old-one")
    assert [(f["trigger_id"], f["kind"]) for f in rig.service.reconcile()] == [
        ("old-one", "record_unreadable")
    ]


def test_a_record_stored_under_another_id_is_not_found(rig):
    rig.create()
    uri = TriggerLayout.for_trigger(ROOT, "copied-one").record
    rig.store.write_bytes(uri, rig.store.read_bytes(TriggerLayout.for_trigger(ROOT, TID).record))

    with pytest.raises(NotFoundError):
        rig.service.get(OWNER, "copied-one")
    assert [t.trigger_id for t in rig.service.list_triggers(OWNER)] == [TID]


@pytest.mark.parametrize("bad", [None, 7, ["x"]])
def test_an_id_that_is_not_a_string_is_just_not_found(rig, bad):
    with pytest.raises(NotFoundError):
        rig.service.get(OWNER, bad)


# --- listing (baseline S4) ----------------------------------------------------------------------


def test_the_records_are_found_without_listing_runs_seen_or_failed(rig):
    class NoDeepListing(InMemoryObjectStore):
        def list_uris(self, prefix):
            assert "/triggers" not in prefix, f"listed every object under {prefix}"
            return super().list_uris(prefix)

    store = NoDeepListing()
    store.__dict__.update(rig.store.__dict__)  # shares the data of the rig's store
    service = rig.build(rig.settings, store=store)
    service.create(OWNER, name="Daily churn", pipeline_name="churn", trigger_id=TID)
    layout = TriggerLayout.for_trigger(ROOT, TID)
    for uri in (layout.run_input("h1"), layout.seen("h1"), layout.failed("h1")):
        store.write_bytes(uri, b"x")

    assert [t.trigger_id for t in service.list_triggers(OWNER)] == [TID]
    assert service.reconcile() == []
    created = service.create(OWNER, name="Second", pipeline_name="churn", trigger_id="second-one")
    assert created.state is TriggerState.ACTIVE


# --- undo (baseline S5 and S6, Fable S8) --------------------------------------------------------


@pytest.mark.parametrize("step", ["create_state_machine", "put_rule", "put_targets", "enable_rule"])
def test_a_call_that_fails_after_it_took_effect_is_undone_too(rig, step):
    fakes = rig.sfn if step == "create_state_machine" else rig.events
    fakes.fail_after[step] = boom("RequestTimeout")

    with pytest.raises(UpstreamError) as raised:
        rig.create()

    assert raised.value.details["left_over"] == []
    assert not rig.sfn.machines and not rig.events.rules and not rig.events.targets
    assert rig.record().state is TriggerState.FAILED


def test_create_refuses_a_rule_name_that_is_in_use_and_leaves_the_rule_alone(rig):
    rig.events.put_rule(Name=RULE, EventPattern="{}", State="ENABLED")
    rig.log.clear()

    with pytest.raises(ConflictError, match="rule"):
        rig.create()

    assert rig.events.rules[RULE]["State"] == "ENABLED" and rig.mutations() == []
    assert not rig.store.exists(TriggerLayout.for_trigger(ROOT, TID).record)


def test_create_refuses_a_machine_name_that_is_in_use_and_leaves_the_machine_alone(rig):
    rig.sfn.create_state_machine(name=RULE, definition="{}", roleArn=IMAGE, type="STANDARD")
    rig.log.clear()

    with pytest.raises(ConflictError, match="state machine"):
        rig.create()

    assert rig.sfn.arn(RULE) in rig.sfn.machines and rig.mutations() == []
    assert not rig.store.exists(TriggerLayout.for_trigger(ROOT, TID).record)


def test_create_stops_when_aws_cannot_say_whether_the_name_is_free(rig):
    rig.events.fail["describe_rule"] = boom("AccessDeniedException")

    with pytest.raises(UpstreamError):
        rig.create()

    assert rig.mutations() == []
    assert not rig.store.exists(TriggerLayout.for_trigger(ROOT, TID).record)


# --- FailedEntryCount (baseline S7, Fable S11) --------------------------------------------------


def failed_entry(code: str) -> dict:
    return {"FailedEntryCount": 1, "FailedEntries": [{"TargetId": "machine", "ErrorCode": code}]}


def test_a_target_that_eventbridge_refuses_rolls_the_create_back(rig):
    rig.events.respond["put_targets"] = failed_entry("ConcurrentModificationException")

    with pytest.raises(UpstreamError) as raised:
        rig.create()

    assert raised.value.details["left_over"] == []
    assert not rig.sfn.machines and not rig.events.rules
    assert rig.record().state is TriggerState.FAILED
    assert "enable_rule" not in [op for _, op in rig.log]


def test_a_target_that_could_not_be_removed_stops_the_delete(rig):
    rig.create()
    rig.events.respond["remove_targets"] = failed_entry("InternalException")

    with pytest.raises(UpstreamError):
        rig.service.delete(OWNER, TID)

    assert rig.record().state is TriggerState.DELETING
    assert rig.sfn.machines and RULE in rig.events.rules  # nothing after the target was removed


def test_a_target_that_is_already_gone_does_not_stop_the_delete(rig):
    rig.create()
    rig.events.respond["remove_targets"] = failed_entry("ResourceNotFoundException")

    rig.service.delete(OWNER, TID)

    assert not rig.sfn.machines and not rig.events.rules


# --- test gaps the reviews name -----------------------------------------------------------------


class RefusingStore(InMemoryObjectStore):
    """Shares the rig's data; refuses to write a trigger record that holds ``marker``."""

    def __init__(self, rig: Rig, marker: bytes, before=lambda: None) -> None:
        super().__init__()
        self.__dict__.update(rig.store.__dict__)
        self._marker, self._before = marker, before

    def write_bytes(self, uri, data):
        if uri.endswith("trigger.json") and self._marker in data:
            self._before()
            raise OSError("disk full")
        super().write_bytes(uri, data)


def test_update_version_puts_the_machine_back_when_the_record_cannot_be_saved(rig):
    rig.create(pipeline_version=1)
    before = rig.record()
    service = rig.build(rig.settings, store=RefusingStore(rig, b'"pipeline_version": 2'))

    with pytest.raises(UpstreamError, match="old version") as raised:
        service.update_version(OWNER, TID, 2)

    assert isinstance(raised.value.__cause__, OSError)
    assert rig.record() == before
    first, second = rig.sfn.ops("update_state_machine")
    assert "churn@v2" in first["definition"] and "churn@v1" in second["definition"]
    assert "churn@v1" in rig.sfn.machines[rig.sfn.arn(RULE)]["definition"]


def test_update_version_keeps_the_first_error_when_the_machine_cannot_be_put_back(rig):
    rig.create(pipeline_version=1)

    def break_step_functions() -> None:
        rig.sfn.fail["update_state_machine"] = boom()

    store = RefusingStore(rig, b'"pipeline_version": 2', before=break_step_functions)
    service = rig.build(rig.settings, store=store)

    with pytest.raises(UpstreamError, match="reconcile") as raised:
        service.update_version(OWNER, TID, 2)

    assert isinstance(raised.value.__cause__, OSError)  # the first error is not hidden
    assert rig.record().pipeline_version == 1


def test_the_list_calls_follow_the_next_token(rig):
    for index in range(3):
        rig.create(trigger_id=f"churn-{index}")
    for name in ("mlf-ghost-1", "mlf-ghost-2"):
        rig.events.put_rule(Name=name, EventPattern="{}", State="ENABLED")
        rig.sfn.create_state_machine(name=name, definition="{}", roleArn=IMAGE, type="STANDARD")
    arn = rig.sfn.arn("mlf-churn-2")
    rig.sfn.running[arn] = [f"{arn.replace('stateMachine', 'execution')}:e{i}" for i in range(3)]
    rig.sfn.page_size = rig.events.page_size = 1

    orphans = rig.service.reconcile()
    assert sorted((f["kind"], f["detail"]) for f in orphans) == [
        ("orphan_machine", "mlf-ghost-1"),
        ("orphan_machine", "mlf-ghost-2"),
        ("orphan_rule", "mlf-ghost-1"),
        ("orphan_rule", "mlf-ghost-2"),
    ]
    assert rig.service._find_machine_arn("churn-2") == arn  # on a later page
    rig.service.delete(OWNER, "churn-2", stop_running=True)

    assert len(rig.sfn.stopped) == 3 and arn not in rig.sfn.machines


def test_update_and_delete_find_the_machine_by_name_when_the_record_has_no_arn(rig):
    rig.create(pipeline_version=1)
    rig.service._save(rig.record(), machine_arn=None)

    rig.service.update_version(OWNER, TID, 2)
    assert rig.sfn.ops("update_state_machine")[0]["stateMachineArn"] == rig.sfn.arn(RULE)
    rig.service._save(rig.record(), machine_arn=None)
    rig.service.delete(OWNER, TID)

    assert not rig.sfn.machines and not rig.events.rules


def test_reserved_characters_in_the_root_key_are_escaped_in_every_path(settings):
    odd = settings.model_copy(update={"artifact_root": "s3://mlf-test-artifacts/it's{a}"})
    states = build_trigger_machine(odd, make_trigger(), make_pipeline())["States"]
    run_data = {"hash": "h1"}

    assert written_key(states["ClaimPut"], run_data) == f"it's{{a}}/triggers/{TID}/seen/h1.json"
    assert written_key(states["CopyInput"], run_data) == f"it's{{a}}/triggers/{TID}/runs/h1/input"
    assert "it\\'s\\{a\\}/" in states["ClaimPut"]["Parameters"]["Key.$"]
    guard = states["Guard"]["Choices"][0]["And"][-1]
    assert guard == {
        "Variable": "$.object.key",
        "StringMatches": f"it's{{a}}/triggers/{TID}/incoming/*.csv",
    }


def test_reconcile_goes_on_when_aws_refuses_a_read_for_one_trigger(rig):
    rig.create()
    rig.create(trigger_id="second-one")
    del rig.events.rules["mlf-second-one"]
    rig.events.fail["list_targets_by_rule"] = ClientError("AccessDeniedException", "scripted")

    findings = rig.service.reconcile(OWNER)

    assert [(f["trigger_id"], f["kind"]) for f in findings] == [
        (TID, "check_failed"),
        ("second-one", "rule_missing"),
    ]
    assert "AccessDeniedException" in findings[0]["detail"]


@pytest.mark.parametrize(
    "change",
    [
        {"InputPath": "$"},
        {"InputTransformer": {"InputTemplate": '{"key":"<key>"}'}},
        {"RoleArn": "arn:aws:iam::123456789012:role/other"},
        {"DeadLetterConfig": {"Arn": "arn:aws:sqs:us-east-1:123456789012:other"}},
    ],
)
def test_reconcile_reports_a_target_whose_input_role_or_queue_was_changed(rig, change):
    rig.create()
    rig.events.targets[RULE][0].update(change)

    assert kinds(rig.service.reconcile(OWNER)) == {"rule_target_settings"}
