"""Saved pipelines: a trained model frozen under a name and a version, for later scoring.

A ``PipelineVersion`` is immutable. It names the experiment and model it came from and records what
scoring needs to refuse a bad input early: the feature columns, the training image and the library
versions. The artifacts themselves are *copied* into the pipeline's own snapshot (an
experiment-shaped tree), because a retrain archives and clears the experiment's own copies.
"""

from datetime import datetime

from pydantic import Field

from ml_engine.contracts.common import ProblemType, StrictModel

PIPELINE_SCHEMA_VERSION = "1.0"


class PipelineVersion(StrictModel):
    schema_version: str = PIPELINE_SCHEMA_VERSION
    name: str
    version: int = Field(ge=1)
    #: The experiment the model was trained in. Scoring runs are recorded under it.
    experiment_id: str
    model_name: str
    problem_type: ProblemType
    target_column: str
    #: The columns the scored file must contain (the model's usable features, before derivation).
    feature_columns: list[str] = Field(default_factory=list)
    #: SHA-256 of the frozen experiment configuration the model was trained with.
    config_hash: str
    primary_metric: str | None = None
    primary_score: float | None = None
    #: The image the model was trained on, when it was recorded.
    training_image_uri: str | None = None
    library: str | None = None
    library_version: str | None = None
    package_versions: dict[str, str] = Field(default_factory=dict)
    #: Base URI of the experiment-shaped snapshot. Never shown to the model.
    snapshot_uri: str
    created_at: datetime
    created_by: str | None = None
