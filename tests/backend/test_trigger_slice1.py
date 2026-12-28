"""Trigger slice 1: contract, paths, loop guard and settings. Offline; nothing touches AWS."""

import json
import re
from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from backend.config import Settings
from ml_engine.contracts.pipeline import (
    TRIGGER_ID_PATTERN,
    TriggerCaps,
    TriggerRecord,
    TriggerState,
)
from ml_engine.io.layout import (
    TriggerLayout,
    trigger_incoming_filter,
    trigger_matches_incoming,
    trigger_prefix_problems,
)

ROOT = "s3://mlf-test-artifacts/ml-factory"
TID = "churn-daily"
INPUT = f"triggers/{TID}/incoming/"
OUTPUT = f"triggers/{TID}/results/"
NOW = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)


def record(**changes) -> TriggerRecord:
    fields = {
        "trigger_id": TID,
        "name": "Daily churn scoring",
        "pipeline_name": "churn",
        "pipeline_version": 2,
        "input_prefix": INPUT,
        "output_prefix": OUTPUT,
        "suffix": ".csv",
        "file_format": "csv",
        "passthrough_columns": ["customer_id"],
        "rule_arn": "arn:aws:events:eu-west-1:123456789012:rule/mlf-churn-daily",
        "machine_arn": "arn:aws:states:eu-west-1:123456789012:stateMachine:mlf-churn-daily",
        "created_by": "owner@example.com",
        "created_at": NOW,
        "updated_at": NOW,
    }
    return TriggerRecord(**{**fields, **changes})


# --- contract -----------------------------------------------------------------------------------


def test_the_record_round_trips_through_json():
    original = record(state=TriggerState.PAUSED_FAILURES, caps=TriggerCaps(files_per_day=5))

    assert TriggerRecord.model_validate_json(original.model_dump_json()) == original


def test_defaults_are_a_creating_trigger_with_the_default_caps():
    made = record()

    assert made.state is TriggerState.CREATING
    assert (made.caps.files_per_day, made.caps.max_file_mb, made.caps.max_concurrent) == (20, 500, 2)
    assert made.consecutive_failures == 0


def test_the_model_view_has_no_arns():
    view = record().model_view()

    assert "rule_arn" not in view and "machine_arn" not in view
    assert "arn:" not in str(view)
    assert view["state"] == "creating"


@pytest.mark.parametrize("trigger_id", ["A", "ab", "-abc", "has space", "x" * 41, "a/b"])
def test_a_bad_trigger_id_is_refused(trigger_id):
    with pytest.raises(ValidationError):
        record(trigger_id=trigger_id)


def test_unknown_fields_and_bad_caps_are_refused():
    with pytest.raises(ValidationError):
        record(surprise=1)
    with pytest.raises(ValidationError):
        TriggerCaps(max_file_mb=0)


# --- paths --------------------------------------------------------------------------------------


def test_every_trigger_path_is_under_the_trigger_folder():
    layout = TriggerLayout.for_trigger(ROOT, TID)
    base = f"{ROOT}/triggers/{TID}"

    assert layout.record == f"{base}/trigger.json"
    assert layout.run_base("h1") == f"{base}/runs/h1"
    assert layout.run_input("h1") == f"{base}/runs/h1/input"
    assert layout.run_request("h1") == f"{base}/runs/h1/scoring/h1/request.json"
    assert layout.seen("h1") == f"{base}/seen/h1.json"
    assert layout.failed("h1") == f"{base}/failed/h1.json"
    assert layout.rejected("h1") == f"{base}/rejected/h1.json"
    assert layout.incoming_prefix == f"{base}/incoming/"
    assert TriggerLayout.namespace_prefix(ROOT) == f"{ROOT}/triggers/"


def test_the_filter_is_anchored_to_incoming():
    assert trigger_incoming_filter(TID, ".csv") == {"prefix": INPUT, "suffix": ".csv"}
    assert trigger_incoming_filter(TID, None) == {"prefix": INPUT}
    assert trigger_matches_incoming(f"{INPUT}2026/a.csv", TID, ".csv")
    assert not trigger_matches_incoming(f"{INPUT}a.tmp", TID, ".csv")
    assert not trigger_matches_incoming("triggers/other/incoming/a.csv", TID, ".csv")


# --- prefix rules -------------------------------------------------------------------------------


def test_the_default_prefixes_are_allowed():
    assert trigger_prefix_problems(TID, INPUT, OUTPUT, ".csv") == []
    assert trigger_prefix_problems(TID, f"{INPUT}2026", f"{OUTPUT}x/y", None) == []


@pytest.mark.parametrize(
    ("input_prefix", "output_prefix"),
    [
        ("data/incoming/", OUTPUT),  # outside the trigger
        ("triggers/other/incoming/", OUTPUT),  # another trigger's folder
        (f"triggers/{TID}/", OUTPUT),  # not under incoming/
        (INPUT, f"triggers/{TID}/incoming/out/"),  # output inside incoming/
        (INPUT, f"triggers/{TID}/incoming/"),
        (INPUT, f"triggers/{TID}/"),  # output contains incoming/
        (INPUT, "triggers/"),
        (INPUT, f"triggers/{TID}/seen/"),  # the trigger's own markers
        (INPUT, f"triggers/{TID}/runs/"),  # where the runs write
        (INPUT, f"triggers/{TID}/runs/h1"),
        (INPUT, f"triggers/{TID}/trigger.json"),  # the record key
        (INPUT, f"triggers/{TID}/out put/"),  # odd characters
        (INPUT, f"triggers/{TID}/out\n/"),
        (INPUT, f"triggers/{TID}/%69ncoming/"),
        (INPUT, f"triggers/{TID}/\u0131ncoming/"),
        (f"triggers/{TID}/incoming/a b/", OUTPUT),
        (INPUT, "other/out/"),
        (INPUT, f"triggers/{TID}/../x/"),
        (INPUT, f"s3://elsewhere/triggers/{TID}/runs/"),
        (INPUT, f"/triggers/{TID}/runs/"),
        (INPUT, ""),
        ("", OUTPUT),
    ],
)
def test_prefixes_outside_the_trigger_or_that_could_loop_are_refused(input_prefix, output_prefix):
    assert trigger_prefix_problems(TID, input_prefix, output_prefix)


@pytest.mark.parametrize("suffix", ["csv", ".", "/.csv", ".csv\n", ".c sv", ".%63sv"])
def test_a_bad_suffix_is_refused(suffix):
    assert trigger_prefix_problems(TID, INPUT, OUTPUT, suffix)


_segment = st.text(alphabet="abcdefgh0123_-.", min_size=0, max_size=6)
_prefixes = st.lists(_segment, min_size=0, max_size=4).map("/".join)
_names = st.text(alphabet="abcdef0123_-./", min_size=1, max_size=12)
_suffixes = st.sampled_from([None, ".csv", ".parquet", ".c"])


@given(
    tail=_prefixes,
    head=st.sampled_from(
        [
            f"triggers/{TID}/",
            f"triggers/{TID}",
            f"triggers/{TID}/incoming/",
            f"triggers/{TID}/incoming",
            f"triggers/{TID}/runs/",
            "triggers/",
            "",
        ]
    ),
    name=_names,
    suffix=_suffixes,
)
def test_no_allowed_output_prefix_can_match_the_incoming_filter(tail, head, name, suffix):
    """Whatever prefix the rules accept, an object written under it never starts the machine."""
    output_prefix = head + tail
    if trigger_prefix_problems(TID, INPUT, output_prefix, suffix):
        return
    written = output_prefix.rstrip("/") + "/" + name

    assert not trigger_matches_incoming(written, TID, suffix)


@given(run_hash=st.text(alphabet="0123456789abcdef", min_size=1, max_size=16), suffix=_suffixes)
def test_no_path_the_layout_writes_can_match_the_incoming_filter(run_hash, suffix):
    layout = TriggerLayout.for_trigger("s3://b", TID)
    written = [
        layout.record,
        layout.run_base(run_hash) + "/scoring/s/predictions.csv",
        layout.run_input(run_hash),
        layout.run_request(run_hash),
        layout.seen(run_hash),
        layout.failed(run_hash),
        layout.rejected(run_hash),
    ]
    keys = [uri.removeprefix("s3://b/") for uri in written]

    assert not any(trigger_matches_incoming(key, TID, suffix) for key in keys)


# --- trigger id (review F1, F7) ---------------------------------------------------------------


@pytest.mark.parametrize("bad", ["..", "", "a/b", "abc\n", "ab", "Abc", "t1/incoming/x", "-abc"])
def test_a_bad_trigger_id_is_refused_by_every_helper(bad):
    with pytest.raises(ValueError):
        TriggerLayout.for_trigger("s3://b", bad)
    with pytest.raises(ValueError):
        trigger_incoming_filter(bad, None)
    with pytest.raises(ValueError):
        trigger_matches_incoming("triggers/x/incoming/f.csv", bad, None)
    problems = trigger_prefix_problems(bad, INPUT, OUTPUT)
    assert problems and "trigger_id" in problems[0]


def test_the_id_pattern_does_not_accept_a_trailing_newline():
    assert re.fullmatch(TRIGGER_ID_PATTERN, TID)
    assert not re.fullmatch(TRIGGER_ID_PATTERN, TID + "\n")


# --- the record re-checks its prefixes (review F3) -----------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"output_prefix": f"triggers/{TID}/incoming/out/"},
        {"input_prefix": "triggers/other/incoming/"},
        {"output_prefix": f"triggers/{TID}/runs/"},
        {"suffix": "csv"},
    ],
)
def test_a_record_with_unsafe_prefixes_does_not_load(changes):
    good = record().model_dump_json()
    bad = {**json.loads(good), **changes}

    with pytest.raises(ValidationError):
        TriggerRecord.model_validate_json(json.dumps(bad))


# --- settings -----------------------------------------------------------------------------------


def _settings(**changes) -> Settings:
    return Settings(
        artifact_root="s3://mlf-test-artifacts/ml-factory",
        sagemaker_execution_role_arn="arn:aws:iam::123456789012:role/mlf-sagemaker-job",
        **changes,
    )


def test_triggers_are_off_by_default_and_the_defaults_are_valid():
    settings = _settings()

    assert settings.triggers_enabled is False
    assert settings.trigger_events_role_arn == settings.trigger_machine_role_arn == ""
    assert settings.trigger_dlq_arn == ""
    assert (settings.trigger_max_per_owner, settings.trigger_fail_pause_after) == (5, 3)
    assert settings.problems() == []


def test_enabling_triggers_needs_both_roles_and_the_dlq():
    problems = _settings(triggers_enabled=True).problems()

    assert sum("is required when triggers are enabled" in p for p in problems) == 3


def test_enabled_triggers_with_good_arns_have_no_problems():
    settings = _settings(
        triggers_enabled=True,
        trigger_events_role_arn="arn:aws:iam::123456789012:role/mlf-trigger-events",
        trigger_machine_role_arn="arn:aws:iam::123456789012:role/mlf-trigger-machine",
        trigger_dlq_arn="arn:aws:sqs:eu-west-1:123456789012:mlf-trigger-dlq",
    )

    assert settings.problems() == []


def test_a_malformed_arn_is_a_problem_even_when_triggers_are_off():
    problems = _settings(trigger_dlq_arn="not-an-arn", trigger_events_role_arn="role/x").problems()

    assert len(problems) == 2


@pytest.mark.parametrize(
    "field", ["trigger_default_max_file_mb", "trigger_default_files_per_day", "trigger_fail_pause_after"]
)
def test_out_of_range_caps_are_refused(field):
    with pytest.raises(ValidationError):
        _settings(**{field: 0})
