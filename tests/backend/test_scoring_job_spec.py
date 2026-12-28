"""The scoring processing-job request is built by one function and never changes shape.

``tests/fixtures/scoring_job_spec_golden.json`` was captured from ``start_scoring`` BEFORE the
job spec moved into ``build_scoring_request``. Manual scoring must stay byte-for-byte identical, and
a later state machine generator reads the same function.
"""

import json
from pathlib import Path

import pytest

from backend.orchestration import sagemaker as sagemaker_module
from backend.orchestration.sagemaker import build_scoring_request
from ml_engine.contracts.execution import WorkflowKind
from ml_engine.io import ExperimentLayout
from tests.backend.conftest import IMAGE
from tests.support.datasets import ARTIFACT_ROOT
from tests.support.experiments import make_record

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "scoring_job_spec_golden.json"
EXP = "exp-abc123"
DATASET = "s3://mlf-test-approved/curated/churn.csv"
OTHER_IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/ml-factory-train@sha256:" + "b" * 64


def capture(orchestrator, sagemaker, monkeypatch) -> dict:
    """Run ``start_scoring`` for the default and the pinned-image case; return both requests."""
    monkeypatch.setattr(
        sagemaker_module,
        "new_execution_id",
        lambda experiment_id, kind: f"{experiment_id}.{kind.value}.deadbeef",
    )
    layout = ExperimentLayout.for_experiment(ARTIFACT_ROOT, EXP)
    record = make_record(layout, EXP, DATASET)
    orchestrator.start_scoring(record, "score-0123456789abcdef")
    orchestrator.start_scoring(record, "score-fedcba9876543210", image_uri=OTHER_IMAGE)
    return {
        "default_image": sagemaker.calls[0][1],
        "pinned_image": sagemaker.calls[1][1],
    }


def test_start_scoring_request_is_identical_to_the_golden_capture(
    orchestrator, sagemaker, monkeypatch
):
    captured = capture(orchestrator, sagemaker, monkeypatch)

    assert json.loads(json.dumps(captured)) == json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_the_shared_function_builds_the_request_start_scoring_submits(
    orchestrator, sagemaker, settings, monkeypatch
):
    captured = capture(orchestrator, sagemaker, monkeypatch)
    layout = ExperimentLayout.for_experiment(ARTIFACT_ROOT, EXP)

    rebuilt = build_scoring_request(
        settings,
        experiment_id=EXP,
        execution_id=f"{EXP}.{WorkflowKind.SCORING.value}.deadbeef",
        artifact_base=layout.base,
        scoring_id="score-0123456789abcdef",
        image_uri=IMAGE,
    )

    assert rebuilt == captured["default_image"]


def test_the_artifact_base_decides_where_the_job_writes(settings):
    request = build_scoring_request(
        settings,
        experiment_id="trigger-t1",
        execution_id="trigger-t1.scoring.abc",
        artifact_base="s3://bucket/triggers/t1/runs/h1",
        scoring_id="score-1",
        image_uri=IMAGE,
    )

    args = request["AppSpecification"]["ContainerArguments"]
    assert args[args.index("--artifact-base") + 1] == "s3://bucket/triggers/t1/runs/h1"
    assert args[-2:] == ["--scoring-id", "score-1"]


@pytest.mark.parametrize("key", ["RoleArn", "StoppingCondition", "Tags"])
def test_the_request_keeps_the_guard_fields(settings, key):
    request = build_scoring_request(
        settings,
        experiment_id=EXP,
        execution_id=f"{EXP}.scoring.abc",
        artifact_base="s3://b/x",
        scoring_id="score-1",
        image_uri=IMAGE,
    )

    assert request[key]
