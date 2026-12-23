"""Saved pipelines (pipeline-triggers tasks 1 to 3): save, version, list, and score from the snapshot.

Runs the real stages in-process (``InlineOrchestrator`` over the in-memory store), so a saved
pipeline is scored by the real scoring job reading the snapshot it was frozen into.
"""

import io
from types import SimpleNamespace

import pandas as pd
import pytest

from backend.agent import catalogue, tools_pipelines
from backend.agent.tools import ToolContext
from backend.auth import Principal
from backend.config import Settings
from backend.errors import ConflictError, NotFoundError, ValidationError
from backend.repositories import ExperimentRepository
from backend.schemas import TrainingRequest
from backend.services import AnalysisService, ExperimentService, PipelineService
from ml_engine.contracts.agent import DatasetRef, Session, ToolClass
from ml_engine.contracts.pipeline import PipelineVersion
from ml_engine.io import ExperimentLayout, read_model
from ml_engine.io.layout import PipelineLayout
from tests.support.datasets import APPROVED_PREFIX, ARTIFACT_ROOT, write_dataset
from tests.support.golden import golden_frame
from tests.support.in_memory_store import InMemoryObjectStore
from tests.support.inline_orchestrator import InlineOrchestrator

OWNER = "alice"
FEATURES = ["tenure_months", "monthly_charges", "contract", "is_business", "signup_date"]
TARGET = "churned"
IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/img@sha256:" + "a" * 64


@pytest.fixture
def env():
    store = InMemoryObjectStore()
    settings = Settings(
        artifact_root=ARTIFACT_ROOT,
        allowed_dataset_prefixes=[APPROVED_PREFIX],
        sagemaker_execution_role_arn="arn:aws:iam::123456789012:role/mlf-sagemaker-job",
        stage_image_uri=IMAGE,
    )
    repository = ExperimentRepository(settings=settings, store=store)
    orchestrator = InlineOrchestrator(store)
    experiments = ExperimentService(
        settings=settings, repository=repository, store=store, orchestrator=orchestrator
    )
    analysis = AnalysisService(
        settings=settings,
        repository=repository,
        store=store,
        orchestrator=orchestrator,
        experiments=experiments,
    )
    pipelines = PipelineService(
        settings=settings, repository=repository, store=store, analysis=analysis
    )
    uri = write_dataset(store, "churn.csv", golden_frame())
    record = experiments.create(name="p", dataset_uri=uri, target_column=TARGET, user=OWNER)
    experiments.save_features(record.experiment_id, selected_features=FEATURES)
    experiments.start_training(
        record.experiment_id, TrainingRequest(models=["logistic_regression"])
    )
    assert not orchestrator.failures, orchestrator.failures
    return SimpleNamespace(
        store=store,
        settings=settings,
        experiments=experiments,
        analysis=analysis,
        pipelines=pipelines,
        orchestrator=orchestrator,
        experiment_id=record.experiment_id,
        layout=ExperimentLayout(base=record.artifact_prefix),
    )


def _score_file(env, name="score.csv"):
    return write_dataset(env.store, name, golden_frame().drop(columns=[TARGET]).head(25))


def _clear_run_outputs(env):
    """What a retrain does to the experiment's own copies: the models and the pipelines go."""
    for prefix in (env.layout.models_prefix, env.layout.path("preprocessing")):
        for uri in env.store.list_uris(prefix + "/"):
            env.store.delete(uri)


# --- save and version ----------------------------------------------------------------------


def test_save_records_the_model_and_its_metric_and_copies_a_snapshot(env):
    pipeline = env.pipelines.save(OWNER, env.experiment_id, "churn-model")

    assert (pipeline.name, pipeline.version) == ("churn-model", 1)
    assert pipeline.model_name == "logistic_regression"
    assert pipeline.target_column == TARGET
    assert pipeline.primary_metric and pipeline.primary_score is not None
    assert pipeline.feature_columns
    assert len(pipeline.config_hash) == 64
    snapshot = PipelineLayout.for_version(
        env.settings.artifact_root, OWNER, "churn-model", 1
    ).snapshot
    assert pipeline.snapshot_uri == snapshot.base
    for uri in (
        snapshot.experiment_config,
        snapshot.preparation,
        snapshot.model_artifact("logistic_regression"),
        snapshot.model_metadata("logistic_regression"),
        snapshot.preprocessor("dense_numeric"),
    ):
        assert env.store.exists(uri), uri


def test_saving_again_adds_a_version_and_never_changes_an_earlier_one(env):
    first = env.pipelines.save(OWNER, env.experiment_id, "churn-model")
    layout = PipelineLayout.for_version(env.settings.artifact_root, OWNER, "churn-model", 1)
    before = env.store.read_bytes(layout.record)

    second = env.pipelines.save(OWNER, env.experiment_id, "churn-model")

    assert (first.version, second.version) == (1, 2)
    assert env.store.read_bytes(layout.record) == before
    assert [(p.name, p.version) for p in env.pipelines.list_pipelines(OWNER)] == [
        ("churn-model", 1),
        ("churn-model", 2),
    ]
    assert env.pipelines.get(OWNER, "churn-model").version == 2
    assert env.pipelines.get(OWNER, "churn-model", 1).version == 1


def test_names_are_validated_and_unknown_things_are_refused(env):
    for bad in ("", "A", "Has Space", "../x", "x" * 41, "-lead"):
        with pytest.raises(ValidationError):
            env.pipelines.save(OWNER, env.experiment_id, bad)
    with pytest.raises(ConflictError):
        env.pipelines.save(OWNER, env.experiment_id, "ok-name", model_name="random_forest")
    with pytest.raises(NotFoundError):
        env.pipelines.get(OWNER, "missing")
    env.pipelines.save(OWNER, env.experiment_id, "ok-name")
    with pytest.raises(NotFoundError):
        env.pipelines.get(OWNER, "ok-name", 9)


def test_a_failed_save_leaves_no_version_behind(env):
    env.store.delete(env.layout.preparation)
    with pytest.raises(ConflictError):
        env.pipelines.save(OWNER, env.experiment_id, "churn-model")
    assert env.pipelines.list_pipelines(OWNER) == []


def test_pipelines_belong_to_their_owner(env):
    env.pipelines.save(OWNER, env.experiment_id, "churn-model")

    assert env.pipelines.list_pipelines("bob") == []
    with pytest.raises(NotFoundError):
        env.pipelines.get("bob", "churn-model")


# --- score ---------------------------------------------------------------------------------


def test_scoring_reads_the_snapshot_so_a_retrain_cannot_break_it(env):
    pipeline = env.pipelines.save(OWNER, env.experiment_id, "churn-model")
    _clear_run_outputs(env)
    assert not env.store.exists(env.layout.model_artifact("logistic_regression"))

    status = env.pipelines.start_scoring(
        OWNER, "churn-model", dataset_uri=_score_file(env), passthrough_columns=[]
    )

    assert not env.orchestrator.failures, env.orchestrator.failures
    assert status["status"] == "completed"
    assert status["pipeline"] == "churn-model@v1"
    assert status["pipeline_version"] == 1
    assert status["row_count"] == 25
    assert env.orchestrator.scoring_images == [pipeline.training_image_uri]
    report_uri = env.layout.scoring_report(status["scoring_id"])
    predictions = pd.read_csv(io.BytesIO(env.store.read_bytes(status["predictions_uri"])))
    assert len(predictions) == 25 and "prediction" in predictions.columns
    assert env.store.exists(report_uri)


def test_scoring_without_a_pipeline_is_unchanged(env):
    status = env.analysis.start_scoring(
        env.experiment_id, dataset_uri=_score_file(env), passthrough_columns=[]
    )

    assert status["status"] == "completed"
    assert "pipeline" not in status
    assert env.orchestrator.scoring_images == [None]  # no image pinned: the experiment's own


def test_a_file_missing_a_feature_column_fails_with_the_job_error(env):
    env.pipelines.save(OWNER, env.experiment_id, "churn-model")
    frame = golden_frame().drop(columns=[TARGET, "tenure_months"]).head(5)

    status = env.pipelines.start_scoring(
        OWNER, "churn-model", dataset_uri=write_dataset(env.store, "bad.csv", frame)
    )

    assert status["status"] == "failed"
    assert any(
        "FEATURE_COLUMNS_MISSING" in f or "lacks columns" in f for f in env.orchestrator.failures
    )


# --- agent tools ---------------------------------------------------------------------------


def _ctx(env, uri=None):
    refs = []
    if uri:
        refs.append(
            DatasetRef(
                dataset_id="ds_score",
                uri=uri,
                filename="score.csv",
                sha256=None,
                size_bytes=1,
                file_format="csv",
                columns=[],
                row_count=None,
            )
        )
    session = Session.model_construct(
        session_id="s1", owner=OWNER, experiment_ids=[env.experiment_id], datasets=refs
    )
    return ToolContext(
        session=session,
        principal=Principal(user=OWNER),
        services=SimpleNamespace(pipelines=env.pipelines, analysis=env.analysis),
    )


def test_the_pipeline_tools_are_registered_with_the_right_classes():
    registry = catalogue.build_registry(SimpleNamespace())
    expected = {
        "save_pipeline": ToolClass.MUTATING,
        "list_pipelines": ToolClass.READ,
        "get_pipeline": ToolClass.READ,
        "score_dataset": ToolClass.COSTLY,
        "get_scoring": ToolClass.READ,
    }
    for name, tool_class in expected.items():
        assert registry.get(name).tool_class is tool_class, name
    score = registry.get("score_dataset")
    assert score.flags.estimator == "processing"
    assert score.flags.dataset_args == ("dataset_id",)
    assert score.flags.experiment_arg == "experiment_id"
    assert score.job_extractor({"experiment_id": "e1", "execution_id": "x1"})[0].kind == "scoring"
    assert registry.get("save_pipeline").flags.experiment_arg == "experiment_id"


def test_tool_arguments_reject_extra_fields_and_bad_names():
    with pytest.raises(ValueError):
        tools_pipelines.ScoreDatasetArgs.model_validate(
            {
                "experiment_id": "e",
                "pipeline_name": "p1",
                "dataset_id": "d",
                "instance_type": "ml.m5.large",
            }
        )
    with pytest.raises(ValueError):
        tools_pipelines.SavePipelineArgs.model_validate({"experiment_id": "e", "name": "x"})


def test_tools_save_list_and_score_without_showing_storage_locations(env):
    ctx = _ctx(env)
    saved = tools_pipelines.save_pipeline(
        ctx, tools_pipelines.SavePipelineArgs(experiment_id=env.experiment_id, name="churn-model")
    )
    assert saved.data["version"] == 1 and "snapshot_uri" not in saved.data
    assert saved.audit_detail["pipeline"] == "churn-model"

    listed = tools_pipelines.list_pipelines(ctx, tools_pipelines.NoArgs())
    assert listed.data["count"] == 1 and "snapshot_uri" not in listed.data["pipelines"][0]

    uri = _score_file(env)
    scored = tools_pipelines.score_dataset(
        _ctx(env, uri),
        tools_pipelines.ScoreDatasetArgs(
            experiment_id=env.experiment_id,
            pipeline_name="churn-model",
            dataset_id=uri,  # the shell has replaced the dataset id with its URI
            passthrough_columns=[],
        ),
    )
    assert scored.data["status"] == "completed"
    assert scored.data["pipeline"] == "churn-model@v1"
    assert not _has_storage_uri(scored.data)

    again = tools_pipelines.get_scoring(
        ctx, tools_pipelines.GetScoringArgs(experiment_id=env.experiment_id)
    )
    assert again.data["row_count"] == 25 and not _has_storage_uri(again.data)


def test_score_dataset_refuses_a_pipeline_from_another_experiment(env):
    env.pipelines.save(OWNER, env.experiment_id, "churn-model")
    uri = _score_file(env)

    with pytest.raises(ValidationError):
        tools_pipelines.score_dataset(
            _ctx(env, uri),
            tools_pipelines.ScoreDatasetArgs(
                experiment_id="exp-other", pipeline_name="churn-model", dataset_id=uri
            ),
        )


def _has_storage_uri(value) -> bool:
    if isinstance(value, dict):
        return any(_has_storage_uri(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_storage_uri(v) for v in value)
    return isinstance(value, str) and value.startswith("s3://")


def test_pipeline_version_round_trips_through_its_contract(env):
    env.pipelines.save(OWNER, env.experiment_id, "churn-model")
    layout = PipelineLayout.for_version(env.settings.artifact_root, OWNER, "churn-model", 1)

    assert read_model(env.store, layout.record, PipelineVersion).name == "churn-model"
