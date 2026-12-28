"""Saved pipelines: a trained model frozen under a name and a version, for later scoring.

A ``PipelineVersion`` is immutable. It names the experiment and model it came from and records what
scoring needs to refuse a bad input early: the feature columns, the training image and the library
versions. The artifacts themselves are *copied* into the pipeline's own snapshot (an
experiment-shaped tree), because a retrain archives and clears the experiment's own copies.
"""

from datetime import datetime
from enum import StrEnum

from pydantic import Field, model_validator

from ml_engine.contracts.common import ProblemType, StrictModel
from ml_engine.io.layout import TRIGGER_ID_PATTERN, trigger_prefix_problems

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


# --- Triggers: score a new file that lands in a folder (pipeline-triggers, design section 8) ---
TRIGGER_SCHEMA_VERSION = "1.0"


class TriggerState(StrEnum):
    CREATING = "creating"
    ACTIVE = "active"
    PAUSED = "paused"
    #: Paused by the watchdog after too many failed runs in a row.
    PAUSED_FAILURES = "paused_failures"
    DELETING = "deleting"
    FAILED = "failed"


class TriggerCaps(StrictModel):
    """Per-trigger limits. A file over ``max_file_mb`` is rejected, not scored."""

    files_per_day: int = Field(default=20, ge=1, le=1000)
    max_file_mb: int = Field(default=500, ge=1, le=5000)
    max_concurrent: int = Field(default=2, ge=1, le=10)


class TriggerRecord(StrictModel):
    """One trigger. Stored in S3 (``TriggerLayout.record``); that record is the source of truth."""

    schema_version: str = TRIGGER_SCHEMA_VERSION
    trigger_id: str = Field(pattern=TRIGGER_ID_PATTERN)
    name: str
    pipeline_name: str
    pipeline_version: int = Field(ge=1)
    previous_version: int | None = Field(default=None, ge=1)
    #: Relative to the artifact root. Both sit under ``triggers/<trigger_id>/``; see
    #: ``ml_engine.io.layout.trigger_prefix_problems``.
    input_prefix: str
    output_prefix: str
    #: File suffix the rule matches (``.csv``). ``None`` matches every key under the input prefix.
    suffix: str | None = None
    #: Resolved once at create time, because the machine skips ``validate_dataset``.
    file_format: str
    passthrough_columns: list[str] = Field(default_factory=list)
    caps: TriggerCaps = Field(default_factory=TriggerCaps)
    state: TriggerState = TriggerState.CREATING
    #: Never shown to a model; ``model_view`` leaves them out.
    rule_arn: str | None = None
    machine_arn: str | None = None
    consecutive_failures: int = Field(default=0, ge=0)
    last_run_at: datetime | None = None
    created_by: str
    session_id: str | None = None
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="after")
    def _prefixes_are_safe(self) -> "TriggerRecord":
        """The loop guard is part of the type: a record read from S3 is checked again too."""
        problems = trigger_prefix_problems(
            self.trigger_id, self.input_prefix, self.output_prefix, self.suffix
        )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def model_view(self) -> dict:
        """What a model may see: no ARNs, no bucket (prefixes are relative to the root)."""
        return self.model_dump(mode="json", exclude={"rule_arn", "machine_arn"})
