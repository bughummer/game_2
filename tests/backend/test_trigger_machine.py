"""The trigger state machine generator: golden ASL, shape, loop safety, same job as manual scoring.

Pure and offline. Nothing here proves AWS accepts the document; see docs/trigger_service_report.md.
"""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.orchestration import sagemaker as sagemaker_module
from backend.orchestration.trigger_machine import build_trigger_machine
from ml_engine.contracts.pipeline import PipelineVersion, TriggerCaps, TriggerRecord
from ml_engine.contracts.scoring import ScoringRequest
from ml_engine.io import ExperimentLayout
from ml_engine.io.layout import trigger_matches_incoming
from tests.backend.conftest import IMAGE, ROLE
from tests.support.datasets import ARTIFACT_ROOT
from tests.support.experiments import make_record

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "trigger_machine_golden.json"
NOW = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)
TID = "churn-daily"
TRAIN_IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/ml-factory-train@sha256:" + "b" * 64
HASH = "0123456789abcdef0123456789abcdef"


def make_trigger(**changes) -> TriggerRecord:
    fields = {
        "trigger_id": TID,
        "name": "Daily churn scoring",
        "pipeline_name": "churn",
        "pipeline_version": 2,
        "input_prefix": f"triggers/{TID}/incoming/",
        "output_prefix": f"triggers/{TID}/results/",
        "suffix": ".csv",
        "file_format": "csv",
        "passthrough_columns": ["customer_id"],
        "created_by": "owner@example.com",
        "created_at": NOW,
        "updated_at": NOW,
    }
    return TriggerRecord(**{**fields, **changes})


def make_pipeline(**changes) -> PipelineVersion:
    fields = {
        "name": "churn",
        "version": 2,
        "experiment_id": "exp-abc123",
        "model_name": "xgboost",
        "problem_type": "binary_classification",
        "target_column": "churned",
        "config_hash": "c" * 64,
        "snapshot_uri": f"{ARTIFACT_ROOT}/pipelines/owner/churn/v2/snapshot",
        "training_image_uri": TRAIN_IMAGE,
        "created_at": NOW,
    }
    return PipelineVersion(**{**fields, **changes})


@pytest.fixture
def machine(settings) -> dict:
    return build_trigger_machine(settings, make_trigger(), make_pipeline())


# --- a tiny evaluator for the intrinsic functions the generator emits ---------------------------
_TOKEN = re.compile(
    r"\s*(States\.Format\(|States\.Array\(|States\.Hash\(|'(?:[^'\\]|\\.)*'|\$(?:\.\w+|\['[^']+'\])+|,|\))"
)
_PATH = re.compile(r"\.(\w+)|\['([^']+)'\]")


def lookup(path: str, context: dict) -> Any:
    """The value at a JSONPath like ``$.object.key`` or ``$.object['version-id']``."""
    value: Any = context
    for dotted, quoted in _PATH.findall(path[1:]):
        value = value[dotted or quoted]
    return value


def _evaluate(text: str, context: dict[str, str]) -> Any:
    tokens = _TOKEN.findall(text)
    assert "".join(tokens).replace(" ", "") == text.replace(" ", ""), text
    position = 0

    def expression() -> Any:
        nonlocal position
        token = tokens[position]
        position += 1
        if token.startswith("'"):
            return re.sub(r"\\(.)", r"\1", token[1:-1])
        if token.startswith("$."):
            return lookup(token, context)
        arguments = []
        while tokens[position] != ")":
            arguments.append(expression())
            if tokens[position] == ",":
                position += 1
        position += 1
        if token == "States.Array(":
            return arguments
        if token == "States.Hash(":
            assert arguments[1] == "MD5"
            return hashlib.md5(arguments[0].encode()).hexdigest()
        return _fill(arguments)

    def _fill(arguments: list[Any]) -> str:
        template, *values = arguments
        parts = template.split("{}")
        assert len(parts) == len(values) + 1, text
        return "".join(p + str(v) for p, v in zip(parts, [*values, ""], strict=True))

    return expression()


def resolve(node: Any, context: dict[str, str]) -> Any:
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key.endswith(".$") and value.startswith("$$."):
                out[key[:-2]] = NOW.isoformat()  # $$.State.EnteredTime
            elif key.endswith(".$"):
                out[key[:-2]] = _evaluate(value, context)
            else:
                out[key] = resolve(value, context)
        return out
    if isinstance(node, list):
        return [resolve(item, context) for item in node]
    return node


def evaluate_jsonata_text(text: str, context: dict[str, str]) -> str:
    """The value of the JSONata the generator emits for a path: string literals joined by ``&``."""
    assert text.startswith("{% ") and text.endswith(" %}"), text
    parts = text[3:-3].split(" & ")
    prefix = "$states.input."
    return "".join(
        context[p[len(prefix) :]] if p.startswith(prefix) else json.loads(p) for p in parts
    )


def written_key(state: dict, context: dict[str, str]) -> str:
    """The key a putObject or copyObject state writes."""
    if state.get("QueryLanguage") == "JSONata":
        return evaluate_jsonata_text(state["Arguments"]["Key"], context)
    return _evaluate(state["Parameters"]["Key.$"], context)


RUN = {"hash": HASH, "bucket": "src-bucket", "key": "triggers/x"}


# --- golden -------------------------------------------------------------------------------------


def test_the_generated_machine_equals_the_golden_file(machine):
    assert json.loads(json.dumps(machine)) == json.loads(GOLDEN.read_text(encoding="utf-8"))


# --- shape --------------------------------------------------------------------------------------


def _targets(state: dict) -> list[str]:
    found = [state["Next"]] if "Next" in state else []
    found += [catch["Next"] for catch in state.get("Catch", [])]
    found += [choice["Next"] for choice in state.get("Choices", [])]
    found += [state["Default"]] if "Default" in state else []
    return found


def test_every_transition_leads_to_a_state_and_every_state_is_reachable(machine):
    states = machine["States"]
    reached, queue = set(), [machine["StartAt"]]
    while queue:
        name = queue.pop()
        if name in reached:
            continue
        reached.add(name)
        assert name in states, name
        queue.extend(_targets(states[name]))

    assert reached == set(states)
    for name, state in states.items():
        if state["Type"] in {"Succeed", "Fail"}:
            continue
        assert _targets(state), f"{name} has no way on"


def test_the_states_run_in_the_documented_order(machine):
    states = machine["States"]

    assert machine["StartAt"] == "Guard" and states["Guard"]["Choices"][0]["Next"] == "HasVersion"
    assert states["Versioned"]["Next"] == states["Unversioned"]["Next"] == "Prepare"
    assert states["Prepare"]["Next"] == "ClaimDoc" and states["ClaimDoc"]["Next"] == "ClaimHead"
    assert states["ClaimHead"]["Next"] == "AlreadySeen"
    assert states["ClaimHead"]["Catch"][0]["Next"] == "ClaimPut"
    assert states["ClaimPut"]["Next"] == "CheckSize"
    assert states["SizeOk"]["Choices"][0]["Next"] == "RejectDetail"
    assert states["SizeOk"]["Default"] == "CopyInput"
    assert states["CopyInput"]["Next"] == "BuildRequest"
    assert states["PutRequest"]["Next"] == "Score"
    assert states["Score"]["Next"] == "Done"
    assert states["Score"]["Resource"] == "arn:aws:states:::sagemaker:createProcessingJob.sync"
    assert states["EmitFailed"]["Parameters"]["Entries"][0]["DetailType"] == "ScoringFailed"
    assert states["ScoringFailed"]["Type"] == "Fail"


def test_the_copy_is_pinned_to_the_etag_of_the_event(machine):
    arguments = machine["States"]["CopyInput"]["Arguments"]

    assert arguments["CopySourceIfMatch"] == "{% $states.input.etag %}"


def test_the_size_cap_comes_from_the_record(settings):
    machine = build_trigger_machine(
        settings, make_trigger(caps=TriggerCaps(max_file_mb=3)), make_pipeline()
    )

    assert machine["States"]["SizeOk"]["Choices"][0]["NumericGreaterThan"] == 3 * 1024 * 1024
    assert machine["States"]["RejectDetail"]["Parameters"]["max_file_mb"] == 3


def test_retry_is_for_throttling_and_capacity_only_and_the_timeout_is_just_above_the_job(settings):
    score = build_trigger_machine(settings, make_trigger(), make_pipeline())["States"]["Score"]
    request = score["Parameters"]

    (retry,) = score["Retry"]
    assert retry["MaxAttempts"] == 2
    assert all("Throttling" in e or "ResourceLimit" in e for e in retry["ErrorEquals"])
    runtime = request["StoppingCondition"]["MaxRuntimeInSeconds"]
    assert runtime < score["TimeoutSeconds"] <= runtime + 600
    assert score["Catch"][-1]["ErrorEquals"] == ["States.ALL"]


def test_the_conditional_claim_is_a_flag_and_replaces_the_head_check(settings):
    machine = build_trigger_machine(
        settings, make_trigger(), make_pipeline(), conditional_claim=True
    )
    states = machine["States"]

    assert "ClaimHead" not in states
    assert states["ClaimDoc"]["Next"] == "ClaimPut"
    assert states["ClaimPut"]["Parameters"]["IfNoneMatch"] == "*"
    assert states["ClaimPut"]["Catch"][0]["Next"] == "ClaimError"
    assert states["ClaimError"]["Choices"][0]["Next"] == "AlreadySeen"
    assert (
        "IfNoneMatch"
        not in build_trigger_machine(settings, make_trigger(), make_pipeline())["States"][
            "ClaimPut"
        ]["Parameters"]
    )


# --- loop safety --------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [None, ".csv"])
def test_nothing_the_machine_writes_can_match_the_incoming_filter(settings, suffix):
    with_prefix = settings.model_copy(update={"artifact_root": f"{ARTIFACT_ROOT}/ml-factory"})
    machine = build_trigger_machine(with_prefix, make_trigger(suffix=suffix), make_pipeline())
    root_key = "ml-factory/"
    written = []
    for state in machine["States"].values():
        if state.get("Resource", "").endswith(("putObject", "copyObject")):
            written.append(written_key(state, RUN))
    assert len(written) == 5

    for target in written:
        for name in ("a.csv", "predictions.csv", "input"):
            key = target.removesuffix("input") + name
            assert key.startswith(root_key)
            assert not trigger_matches_incoming(key.removeprefix(root_key), TID, suffix)
            assert "/incoming/" not in key


# --- the job is the manual scoring job ----------------------------------------------------------


def _normalise(request: dict, base: str, scoring_id: str) -> dict:
    """Drop what legitimately differs: job name, artifact base, scoring id, execution tag."""
    text = json.dumps(request).replace(base, "<base>").replace(scoring_id, "<id>")
    out = json.loads(text)
    out.pop("ProcessingJobName")
    out["Tags"] = [t for t in out["Tags"] if t["Key"] != "ml-factory:execution"]
    return out


def test_the_job_request_equals_what_start_scoring_sends(settings, orchestrator, sagemaker):
    experiment_id = f"trigger-{TID}"
    manual_id = "score-aaaaaaaaaaaa"
    layout = ExperimentLayout.for_experiment(ARTIFACT_ROOT, experiment_id)
    record = make_record(layout, experiment_id, "s3://mlf-test-approved/curated/x.csv")
    original = sagemaker_module.new_execution_id
    sagemaker_module.new_execution_id = lambda exp, kind: f"{exp}.{kind.value}.{HASH}"
    try:
        orchestrator.start_scoring(record, manual_id, image_uri=TRAIN_IMAGE)
    finally:
        sagemaker_module.new_execution_id = original
    manual = sagemaker.calls[0][1]

    parameters = build_trigger_machine(settings, make_trigger(), make_pipeline())["States"][
        "Score"
    ]["Parameters"]
    triggered = resolve(parameters, RUN)
    run_base = f"{ARTIFACT_ROOT}/triggers/{TID}/runs/{HASH}"

    expected = _normalise(manual, layout.base, manual_id)
    actual = _normalise(triggered, run_base, HASH)
    extra = [
        {"Key": "ml-factory:trigger", "Value": TID},
        {"Key": "ml-factory:pipeline", "Value": "churn@v2"},
    ]
    assert actual["Tags"] == expected["Tags"] + extra
    assert actual | {"Tags": expected["Tags"]} == expected
    assert triggered["ProcessingJobName"] == f"mlf-trigger-{HASH}"
    assert len(triggered["ProcessingJobName"]) <= 63
    assert {t["Key"]: t["Value"] for t in triggered["Tags"]}["ml-factory:execution"].endswith(HASH)
    assert triggered["RoleArn"] == ROLE and IMAGE not in json.dumps(triggered)


def test_the_request_the_machine_writes_is_a_valid_scoring_request(machine):
    parameters = machine["States"]["BuildRequest"]["Parameters"]

    document = resolve(parameters, RUN) | {"requested_at": NOW.isoformat()}
    request = ScoringRequest.model_validate(document)

    assert request.scoring_id == HASH and request.experiment_id == f"trigger-{TID}"
    assert request.dataset_uri == f"{ARTIFACT_ROOT}/triggers/{TID}/runs/{HASH}/input"
    assert request.model_base == make_pipeline().snapshot_uri
    assert request.pipeline == "churn@v2" and request.requested_by == f"trigger:{TID}"
    assert request.passthrough_columns == ["customer_id"]
    key = _evaluate(machine["States"]["PutRequest"]["Parameters"]["Key.$"], RUN)
    layout = ExperimentLayout(base=f"{ARTIFACT_ROOT}/triggers/{TID}/runs/{HASH}")
    assert f"s3://mlf-test-artifacts/{key}" == layout.scoring_request(HASH)


def test_a_pipeline_without_a_recorded_image_uses_the_configured_stage_image(settings):
    machine = build_trigger_machine(
        settings, make_trigger(), make_pipeline(training_image_uri=None)
    )

    parameters = machine["States"]["Score"]["Parameters"]
    assert parameters["AppSpecification"]["ImageUri"] == IMAGE
