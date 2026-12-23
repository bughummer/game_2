"""Saved pipelines (pipeline-triggers design D1, D2).

A saved pipeline freezes one trained model under a name and a version. The artifacts scoring needs
are *copied* into the pipeline's own snapshot, an experiment-shaped tree under
``ml-factory/pipelines/<owner>/<name>/v<N>/snapshot/``. A retrain clears the experiment's own
copies, so a reference would not survive it. A version is never changed; a change is a new version.

Scoring with a pipeline reuses the existing batch scoring job: the request points the job at the
snapshot (``ScoringRequest.model_base``) and pins the image the model was trained on. Nothing is
re-fitted and no endpoint is created.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime
from typing import Any

from backend.config import Settings
from backend.errors import ConflictError, NotFoundError, ValidationError
from backend.repositories import ACTIVE_TRAINING_STATUSES, ExperimentRepository
from backend.services.analysis import AnalysisService
from ml_engine.contracts.common import ModelRunStatus
from ml_engine.contracts.config import ExperimentConfig
from ml_engine.contracts.environment import RuntimeEnvironment
from ml_engine.contracts.model import ModelMetadata
from ml_engine.contracts.pipeline import PipelineVersion
from ml_engine.contracts.preparation import PreparationReport
from ml_engine.io import (
    ExperimentLayout,
    ObjectStore,
    copy_object,
    read_model_if_exists,
    write_model,
)
from ml_engine.io.layout import PipelineLayout
from ml_engine.models import get_plugin

LOGGER = logging.getLogger("ml_factory.services.pipelines")

#: Lower-case, digits, ``-`` and ``_``; 2 to 40 characters; safe in an S3 key and in a job name.
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{1,39}$")


def _version_of(prefix: str, uri: str) -> int | None:
    """The version number in ``<prefix>v<N>/pipeline.json``, else ``None``."""
    if not uri.startswith(prefix):
        return None
    parts = uri[len(prefix) :].split("/")
    if len(parts) != 2 or parts[1] != "pipeline.json":
        return None
    match = re.fullmatch(r"v(\d+)", parts[0])
    return int(match.group(1)) if match else None


class PipelineService:
    def __init__(
        self,
        *,
        settings: Settings,
        repository: ExperimentRepository,
        store: ObjectStore,
        analysis: AnalysisService,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._store = store
        self._analysis = analysis

    # --- save ------------------------------------------------------------------------------------
    def save(
        self,
        owner: str,
        experiment_id: str,
        name: str,
        *,
        model_name: str | None = None,
    ) -> PipelineVersion:
        """Freeze a trained model as the next version of pipeline ``name``."""
        if not NAME_PATTERN.fullmatch(name or ""):
            raise ValidationError(
                "A pipeline name is 2 to 40 characters: lower-case letters, digits, '-' and '_', "
                "starting with a letter or digit."
            )
        record = self._repository.get(experiment_id)
        if record.status in ACTIVE_TRAINING_STATUSES:
            raise ConflictError("Training is running; save a pipeline once it has finished.")
        source = ExperimentLayout(base=record.artifact_prefix)

        config = read_model_if_exists(self._store, source.experiment_config, ExperimentConfig)
        preparation = read_model_if_exists(self._store, source.preparation, PreparationReport)
        if config is None or preparation is None:
            raise ConflictError("Train the experiment first; there is nothing to save yet.")

        model = model_name or self._best_model(source)
        metadata = read_model_if_exists(self._store, source.model_metadata(model), ModelMetadata)
        if metadata is None or metadata.status is not ModelRunStatus.COMPLETED:
            raise ConflictError(f"Model '{model}' has no completed training result to save.")
        try:
            strategy = get_plugin(model).preprocessing_strategy
        except Exception as error:  # an unknown or unsupported model type
            raise ValidationError(
                f"Model '{model}' cannot be saved as a pipeline: {error}"
            ) from error

        required = [
            source.experiment_config,
            source.preparation,
            source.model_artifact(model),
            source.model_metadata(model),
            source.preprocessor(strategy),
        ]
        missing = [uri for uri in required if not self._store.exists(uri)]
        if missing:
            raise ConflictError(
                f"The trained artifacts of model '{model}' are incomplete; train it again."
            )

        version = self._next_version(owner, name)
        layout = PipelineLayout.for_version(self._settings.artifact_root, owner, name, version)
        snapshot = layout.snapshot
        for uri in required:
            copy_object(self._store, uri, snapshot.path(uri[len(source.base) :]))
        environment = read_model_if_exists(self._store, source.environment, RuntimeEnvironment)
        if environment is not None:
            copy_object(self._store, source.environment, snapshot.environment)

        pipeline = PipelineVersion(
            name=name,
            version=version,
            experiment_id=experiment_id,
            model_name=model,
            problem_type=preparation.problem_type,
            target_column=preparation.target_column,
            feature_columns=list(preparation.usable_features),
            config_hash=hashlib.sha256(
                self._store.read_bytes(source.experiment_config)
            ).hexdigest(),
            primary_metric=metadata.primary_metric,
            primary_score=metadata.primary_score,
            training_image_uri=environment.image_uri if environment else None,
            library=metadata.library,
            library_version=metadata.library_version,
            package_versions=dict(metadata.package_versions),
            snapshot_uri=snapshot.base,
            created_at=datetime.now(UTC),
            created_by=owner,
        )
        # Written last: a version exists only once its snapshot is complete.
        write_model(self._store, layout.record, pipeline)
        LOGGER.info("Saved pipeline %s v%d from %s", name, version, experiment_id)
        return pipeline

    # --- read ------------------------------------------------------------------------------------
    def list_pipelines(self, owner: str) -> list[PipelineVersion]:
        """Every version of every pipeline the owner saved, by name then version."""
        prefix = PipelineLayout.owner_prefix(self._settings.artifact_root, owner)
        found: list[PipelineVersion] = []
        for uri in self._store.list_uris(prefix):
            if not uri.endswith("/pipeline.json"):
                continue
            item = read_model_if_exists(self._store, uri, PipelineVersion)
            if item is not None:
                found.append(item)
        return sorted(found, key=lambda p: (p.name, p.version))

    def get(self, owner: str, name: str, version: int | None = None) -> PipelineVersion:
        """One version of a pipeline, the latest when ``version`` is omitted."""
        if not NAME_PATTERN.fullmatch(name or ""):
            raise NotFoundError(f"No pipeline named '{name}'.")
        if version is None:
            versions = self._versions(owner, name)
            if not versions:
                raise NotFoundError(f"No pipeline named '{name}'.")
            version = max(versions)
        layout = PipelineLayout.for_version(self._settings.artifact_root, owner, name, version)
        found = read_model_if_exists(self._store, layout.record, PipelineVersion)
        if found is None:
            raise NotFoundError(f"No version {version} of pipeline '{name}'.")
        return found

    # --- score -----------------------------------------------------------------------------------
    def start_scoring(
        self,
        owner: str,
        name: str,
        *,
        dataset_uri: str,
        version: int | None = None,
        passthrough_columns: list[str] | None = None,
        file_format: str | None = None,
    ) -> dict[str, Any]:
        """Score a file with a saved pipeline. Returns at once; the job runs on SageMaker."""
        pipeline = self.get(owner, name, version)
        status = self._analysis.start_scoring(
            pipeline.experiment_id,
            dataset_uri=dataset_uri,
            passthrough_columns=passthrough_columns,
            file_format=file_format,
            user=owner,
            pipeline=pipeline,
        )
        return {**status, "pipeline_version": pipeline.version}

    # --- helpers ---------------------------------------------------------------------------------
    def _versions(self, owner: str, name: str) -> list[int]:
        prefix = PipelineLayout.name_prefix(self._settings.artifact_root, owner, name)
        versions = (_version_of(prefix, uri) for uri in self._store.list_uris(prefix))
        return [v for v in versions if v is not None]

    def _next_version(self, owner: str, name: str) -> int:
        return max(self._versions(owner, name), default=0) + 1

    def _best_model(self, source: ExperimentLayout) -> str:
        from ml_engine.contracts.comparison import ComparisonReport

        comparison = read_model_if_exists(self._store, source.comparison, ComparisonReport)
        if comparison is None or not comparison.best_model:
            raise ConflictError("Train the experiment first; there is no best model yet.")
        return comparison.best_model


__all__ = ["NAME_PATTERN", "PipelineService"]
