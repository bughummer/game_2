"""Saved-pipeline tools (pipeline-triggers design D6, phases 1 and 2).

* ``save_pipeline`` (mutating): freeze a trained model as the next version of a named pipeline.
* ``list_pipelines`` and ``get_pipeline`` (read): the user's own saved versions.
* ``score_dataset`` (costly): score a session dataset with a saved pipeline. Starts one SageMaker
  Processing job; it needs the user's approval like any costly call. Nothing is re-fitted and no
  endpoint is created.
* ``get_scoring`` (read): the status and the prediction summary of a scoring run.

Every tool takes the experiment the pipeline came from where one is involved, so the shell's
session-link and ownership checks apply unchanged. The model never sees a storage URI: the
snapshot location and the predictions location are dropped from every result.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.agent.tools import AwaitedJobSpec, ToolContext, ToolFlags, ToolOutput, ToolRegistry
from backend.agent.tools_training import _file_format, _redact
from backend.errors import ValidationError
from ml_engine.contracts.agent import ToolClass
from ml_engine.contracts.execution import WorkflowKind

_ID = Field(min_length=1, max_length=200)
_NAME = Field(min_length=2, max_length=40)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_Args):
    pass


class SavePipelineArgs(_Args):
    experiment_id: str = _ID
    name: str = Field(
        min_length=2,
        max_length=40,
        description="Lower-case letters, digits, '-' and '_'. Saving again adds a new version.",
    )
    model_name: str | None = Field(
        default=None, min_length=1, max_length=200, description="Omit to save the best model."
    )


class GetPipelineArgs(_Args):
    name: str = _NAME
    version: int | None = Field(default=None, ge=1, description="Omit for the latest version.")


class ScoreDatasetArgs(_Args):
    experiment_id: str = Field(
        min_length=1, max_length=200, description="The experiment the pipeline was saved from."
    )
    pipeline_name: str = _NAME
    dataset_id: str = Field(min_length=1, max_length=200, description="A session dataset id.")
    version: int | None = Field(default=None, ge=1, description="Omit for the latest version.")
    passthrough_columns: list[str] | None = Field(
        default=None,
        description="Columns copied to the output so rows can be joined back. "
        "Omit to use the business context's entity id column.",
    )


class GetScoringArgs(_Args):
    experiment_id: str = _ID
    scoring_id: str | None = Field(default=None, min_length=1, max_length=200)


def _summary(pipeline: Any) -> dict[str, Any]:
    """What the model may see of a pipeline: no storage location."""
    return _redact(pipeline.model_dump(mode="json", exclude={"snapshot_uri"}))


# --- handlers ------------------------------------------------------------------------------


def save_pipeline(ctx: ToolContext, args: SavePipelineArgs) -> ToolOutput:
    pipeline = ctx.services.pipelines.save(
        ctx.principal.user, args.experiment_id, args.name, model_name=args.model_name
    )
    return ToolOutput(
        data={"experiment_id": args.experiment_id, **_summary(pipeline)},
        audit_detail={
            "pipeline": pipeline.name,
            "version": str(pipeline.version),
            "model_name": pipeline.model_name,
        },
    )


def list_pipelines(ctx: ToolContext, _args: NoArgs) -> ToolOutput:
    items = ctx.services.pipelines.list_pipelines(ctx.principal.user)
    return ToolOutput(
        data={"count": len(items), "pipelines": [_summary(item) for item in items]},
    )


def get_pipeline(ctx: ToolContext, args: GetPipelineArgs) -> ToolOutput:
    pipeline = ctx.services.pipelines.get(ctx.principal.user, args.name, args.version)
    return ToolOutput(data=_summary(pipeline))


def score_dataset(ctx: ToolContext, args: ScoreDatasetArgs) -> ToolOutput:
    services = ctx.services
    pipeline = services.pipelines.get(ctx.principal.user, args.pipeline_name, args.version)
    if pipeline.experiment_id != args.experiment_id:
        # The shell checked this experiment is linked and owned; the pipeline must be its own.
        raise ValidationError(
            f"Pipeline '{pipeline.name}' was saved from a different experiment. "
            f"Use experiment {pipeline.experiment_id}."
        )
    uri = args.dataset_id  # the shell has replaced the dataset id with its URI
    status = services.pipelines.start_scoring(
        ctx.principal.user,
        pipeline.name,
        version=pipeline.version,
        dataset_uri=uri,
        passthrough_columns=args.passthrough_columns,
        file_format=_file_format(ctx, uri),
    )
    return ToolOutput(
        data={"experiment_id": args.experiment_id, **_redact(status)},
        audit_detail={
            "pipeline": pipeline.name,
            "version": str(pipeline.version),
            "scoring_id": str(status.get("scoring_id")),
            "dataset_uri": uri,
        },
    )


def get_scoring(ctx: ToolContext, args: GetScoringArgs) -> ToolOutput:
    status = ctx.services.analysis.scoring(args.experiment_id, args.scoring_id)
    return ToolOutput(data={"experiment_id": args.experiment_id, **_redact(status)})


def _scoring_jobs(data: dict) -> list[AwaitedJobSpec]:
    execution_id = data.get("execution_id")
    experiment_id = data.get("experiment_id")
    if not isinstance(execution_id, str) or not execution_id:
        return []
    if not isinstance(experiment_id, str) or not experiment_id:
        return []
    return [AwaitedJobSpec(execution_id, experiment_id, WorkflowKind.SCORING.value)]


# --- registration --------------------------------------------------------------------------


def register(registry: ToolRegistry, services: Any) -> None:
    del services  # handlers use ctx.services at call time
    registry.register(
        "save_pipeline",
        classes=[ToolClass.MUTATING],
        description=(
            "Save a trained model as a named pipeline version, for scoring new files later. "
            "The version keeps its own copy of the fitted preprocessing and model, so retraining "
            "the experiment does not change it. Saving the same name again adds a new version. "
            "Only a model that finished training can be saved (best model when none is named)."
        ),
        input_model=SavePipelineArgs,
        handler=save_pipeline,
        flags=ToolFlags(experiment_arg="experiment_id", audit_action="save_pipeline"),
    )
    registry.register(
        "list_pipelines",
        classes=[ToolClass.READ],
        description="List the user's saved pipeline versions with their training metric.",
        input_model=NoArgs,
        handler=list_pipelines,
        flags=ToolFlags(),
    )
    registry.register(
        "get_pipeline",
        classes=[ToolClass.READ],
        description="Get one saved pipeline version (latest when no version is given).",
        input_model=GetPipelineArgs,
        handler=get_pipeline,
        flags=ToolFlags(),
    )
    registry.register(
        "score_dataset",
        classes=[ToolClass.COSTLY],
        description=(
            "Score a session dataset with a saved pipeline. Starts one SageMaker job that writes "
            "the predictions; it does not refit anything and the target column is not needed. "
            "The file must contain the columns the model was trained on. Returns the scoring id; "
            "read the outcome with get_scoring."
        ),
        input_model=ScoreDatasetArgs,
        handler=score_dataset,
        flags=ToolFlags(
            experiment_arg="experiment_id",
            dataset_args=("dataset_id",),
            estimator="processing",
            audit_action="score_dataset",
        ),
        job_extractor=_scoring_jobs,
    )
    registry.register(
        "get_scoring",
        classes=[ToolClass.READ],
        description=(
            "Get a batch scoring run (latest when no id is given): status, row count and the "
            "summary of the predictions. The predictions file itself is not shown."
        ),
        input_model=GetScoringArgs,
        handler=get_scoring,
        flags=ToolFlags(experiment_arg="experiment_id"),
    )
