"""Pipeline triggers: score a file that lands in a folder (design sections 2, 6, 8, 9; spec task 7).

``TriggerService`` owns the life of one trigger: an S3 record (the source of truth), a Step
Functions Standard machine (``trigger_machine.build_trigger_machine``) and an EventBridge rule that
starts it. The clients are injected (``events``, ``stepfunctions`` and the S3 ``store``), so nothing
here imports ``boto3``. Every path comes from ``TriggerLayout``.

No route, agent tool, IAM file or watchdog uses it yet. ``APPROVAL_REQUIRED`` names the methods a
later tool must put behind the owner's approval in every mode; ``pause`` needs none (it only stops
spend). While ``triggers_enabled`` is false (or a role or queue ARN is empty) the service refuses
what starts spend: ``create``, ``resume`` and ``update_version``. ``pause``, ``delete`` and the
reads (``get``, ``list_triggers``, ``reconcile``) keep working, so switching the feature off never
leaves a rule running that nobody can stop.

shortcut: one backend process. Two ``create`` calls with the same id at the same moment can both
pass the checks; use a conditional S3 write for the record before running several replicas.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from backend.config import Settings
from backend.errors import (
    ConflictError,
    FeatureDisabledError,
    NotFoundError,
    UpstreamError,
    ValidationError,
)
from backend.orchestration.trigger_machine import TRIGGER_INPUT_PATH, build_trigger_machine
from backend.services.pipelines import PipelineService
from ml_engine.contracts.pipeline import (
    TRIGGER_ID_PATTERN,
    PipelineVersion,
    TriggerCaps,
    TriggerRecord,
    TriggerState,
)
from ml_engine.io import ObjectNotFoundError, ObjectStore, write_model
from ml_engine.io.layout import (
    TRIGGER_INCOMING_DIR,
    TRIGGER_NAMESPACE,
    TriggerLayout,
    trigger_incoming_filter,
)
from ml_engine.io.uri import detect_format, parse_s3_uri

LOGGER = logging.getLogger("ml_factory.services.triggers")

#: ``mlf-<trigger_id>`` names the rule and the machine.
NAME_PREFIX = "mlf-"
#: Methods a later tool puts behind the owner's approval in every mode (design section 9).
APPROVAL_REQUIRED = frozenset({"create", "resume", "update_version", "delete"})
#: Target retry: events older than this are dropped to the dead-letter queue.
_MAX_EVENT_AGE_SECONDS = 3600
_MAX_RETRIES = 3
_TARGET_ID = "machine"
_LIVE = frozenset({TriggerState.ACTIVE, TriggerState.PAUSED, TriggerState.PAUSED_FAILURES})
_GONE = {"ResourceNotFoundException", "StateMachineDoesNotExist", "NotFound"}
#: What the scoring job can read (``ml_engine/io/dataset.py``). It downloads the file without its
#: extension, so a compressed file is not recognised either.
_SCORABLE_FORMATS = frozenset({"csv", "tsv", "parquet"})


class _UnreadableRecord(ConflictError):
    """The owner's ``trigger.json`` exists but no longer validates. ``delete`` still works."""


def resource_name(trigger_id: str) -> str:
    return f"{NAME_PREFIX}{trigger_id}"


def rule_pattern(settings: Settings, trigger_id: str, suffix: str | None) -> dict[str, Any]:
    """The anchored EventBridge pattern: object created in the bucket, key under the root key
    prefix and the trigger's ``incoming/`` folder, and the suffix when there is one.

    shortcut: prefix plus suffix needs the ``wildcard`` operator, which no offline test can confirm;
    a smoke test must show the rule matches ``incoming/x.csv`` and not ``incoming/x.txt``.
    """
    bucket, root_key = parse_s3_uri(settings.artifact_root)
    if "*" in root_key:
        raise ValidationError("The artifact root must not contain '*'.")
    rule = trigger_incoming_filter(trigger_id, suffix)
    prefix = (root_key.strip("/") + "/" if root_key.strip("/") else "") + rule["prefix"]
    key = {"wildcard": f"{prefix}*{rule['suffix']}"} if "suffix" in rule else {"prefix": prefix}
    return {
        "source": ["aws.s3"],
        "detail-type": ["Object Created"],
        "detail": {"bucket": {"name": [bucket]}, "object": {"key": [key]}},
    }


def _code(error: Exception) -> str:
    return getattr(error, "response", {}).get("Error", {}).get("Code", "")


def _gone(error: Exception) -> bool:
    return _code(error) in _GONE


def _stock_image(settings: Settings) -> str:
    """The image manual scoring uses for a pipeline that recorded none."""
    from backend.aws.images import resolve_stage_image  # imports the SageMaker SDK lazily

    return resolve_stage_image(settings).uri


class TriggerService:
    def __init__(
        self,
        *,
        settings: Settings,
        store: ObjectStore,
        pipelines: PipelineService,
        events: Any,
        stepfunctions: Any,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        image_resolver: Callable[[Settings], str] = _stock_image,
    ) -> None:
        self._settings = settings
        self._store = store
        self._pipelines = pipelines
        self._events = events
        self._sfn = stepfunctions
        self._clock = clock
        self._image_resolver = image_resolver

    # --- create ----------------------------------------------------------------------------------
    def create(
        self,
        owner: str,
        *,
        name: str,
        pipeline_name: str,
        pipeline_version: int | None = None,
        suffix: str | None = ".csv",
        trigger_id: str | None = None,
        file_format: str | None = None,
        passthrough_columns: list[str] | None = None,
        caps: dict[str, int] | None = None,
        session_id: str | None = None,
    ) -> TriggerRecord:
        """Create and enable a trigger. Undoes every step it took when one fails."""
        self._require_enabled()
        pipeline = self._pipelines.get(owner, pipeline_name, pipeline_version)  # owner-scoped
        trigger_id = trigger_id or self._new_id(name)
        record = self._new_record(
            owner,
            trigger_id,
            name=name,
            pipeline=pipeline,
            suffix=suffix,
            file_format=file_format,
            passthrough_columns=passthrough_columns,
            caps=caps,
            session_id=session_id,
        )
        definition = self._definition(record, pipeline)  # refuses a trigger with no job image
        layout = TriggerLayout.for_trigger(self._settings.artifact_root, trigger_id)
        if self._store.exists(layout.record):
            raise ConflictError(f"A trigger with id '{trigger_id}' already exists.")
        if len(self._records(owner)) >= self._settings.trigger_max_per_owner:
            limit = self._settings.trigger_max_per_owner
            raise ConflictError(f"You already have {limit} triggers; delete one first.")
        # ``put_rule`` is an upsert and an identical ``create_state_machine`` returns the existing
        # ARN, so a rule or machine left under this name would be taken over and then removed by
        # the undo. Refuse instead; ``reconcile`` lists such leftovers for an operator.
        self._require_names_unused(trigger_id)

        write_model(self._store, layout.record, record)  # creating
        # Each undo step is registered before its call: a call that times out may still have taken
        # effect. Every step tolerates a resource that is not there.
        undo: list[tuple[str, Callable[[], None]]] = []
        created: dict[str, str] = {}
        try:
            undo.append(("machine", lambda: self._delete_machine_of(trigger_id, created)))
            machine_arn = created["machine"] = self._create_machine(record, definition)
            undo.append(("rule", lambda: self._delete_rule(trigger_id)))
            rule_arn = self._put_rule(record)
            undo.append(("target", lambda: self._remove_target(trigger_id)))
            self._put_target(record, machine_arn)
            undo.append(
                ("enable", lambda: self._events.disable_rule(Name=resource_name(trigger_id)))
            )
            self._events.enable_rule(Name=resource_name(trigger_id))
            record = record.model_copy(
                update={
                    "state": TriggerState.ACTIVE,
                    "machine_arn": machine_arn,
                    "rule_arn": rule_arn,
                    "updated_at": self._clock(),
                }
            )
            write_model(self._store, layout.record, record)
        except Exception as error:
            leftovers = self._undo(undo)
            self._write_state(layout, record, TriggerState.FAILED)
            LOGGER.warning(
                "Trigger %s create failed: %s (left over: %s)", trigger_id, error, leftovers
            )
            suffix_text = (
                f" These could not be undone: {', '.join(leftovers)}." if leftovers else ""
            )
            raise UpstreamError(
                f"The trigger could not be created and was rolled back.{suffix_text}",
                {"trigger_id": trigger_id, "left_over": leftovers},
            ) from error
        LOGGER.info("Created trigger %s for %s@v%d", trigger_id, pipeline.name, pipeline.version)
        return record

    # --- pause, resume ---------------------------------------------------------------------------
    def pause(self, owner: str, trigger_id: str) -> TriggerRecord:
        """Stop new runs. Needs no approval, and works while triggers are switched off."""
        record = self.get(owner, trigger_id)
        if record.state in {TriggerState.PAUSED, TriggerState.PAUSED_FAILURES}:
            return record
        self._require_state(record, {TriggerState.ACTIVE}, "paused")
        self._call_events("disable_rule", Name=resource_name(trigger_id))
        return self._save(record, state=TriggerState.PAUSED)

    def resume(self, owner: str, trigger_id: str) -> TriggerRecord:
        self._require_enabled()
        record = self.get(owner, trigger_id)
        if record.state is TriggerState.ACTIVE:
            return record
        self._require_state(record, {TriggerState.PAUSED, TriggerState.PAUSED_FAILURES}, "resumed")
        self._call_events("enable_rule", Name=resource_name(trigger_id))
        return self._save(record, state=TriggerState.ACTIVE, consecutive_failures=0)

    # --- update version --------------------------------------------------------------------------
    def update_version(self, owner: str, trigger_id: str, version: int) -> TriggerRecord:
        """Point the trigger at another version of its pipeline. ``previous_version`` keeps the old
        one, so calling this with it rolls back one step (and swaps the two)."""
        self._require_enabled()
        record = self.get(owner, trigger_id)
        self._require_state(record, _LIVE, "updated")
        if version == record.pipeline_version:
            raise ConflictError(f"The trigger already uses version {version}.")
        pipeline = self._pipelines.get(owner, record.pipeline_name, version)
        updated = record.model_copy(
            update={"pipeline_version": version, "previous_version": record.pipeline_version}
        )
        # Running executions keep the old definition; ones started within seconds may use either.
        self._update_machine(updated, pipeline)
        try:
            return self._save(updated)
        except Exception as error:
            details = {"trigger_id": trigger_id}
            try:
                old = self._pipelines.get(owner, record.pipeline_name, record.pipeline_version)
                self._update_machine(record, old)
            except Exception:
                LOGGER.exception("Trigger %s: the machine could not be put back", trigger_id)
                raise UpstreamError(
                    "The trigger could not be saved and its state machine still has the new "
                    "version; run reconcile.",
                    details,
                ) from error
            raise UpstreamError(
                "The trigger could not be saved; it still uses the old version.", details
            ) from error

    # --- delete ----------------------------------------------------------------------------------
    def delete(self, owner: str, trigger_id: str, *, stop_running: bool = False) -> None:
        """Disable the rule, remove the target, optionally stop running executions, delete the
        machine and the rule, then the record. Everything else under ``triggers/<id>/`` stays
        (``runs/`` holds the predictions). Safe to call again after a failure. Works while triggers
        are switched off, and for a record of this owner that no longer validates."""
        try:
            arn = self._save(self.get(owner, trigger_id), state=TriggerState.DELETING).machine_arn
        except _UnreadableRecord:
            arn = None
        arn = arn or self._find_machine_arn(trigger_id)
        try:
            self._tolerate(lambda: self._events.disable_rule(Name=resource_name(trigger_id)))
            self._tolerate(lambda: self._remove_target(trigger_id))
            if stop_running and arn:
                self._stop_executions(arn)
            if arn:
                self._tolerate(lambda: self._delete_machine(arn))
            self._tolerate(lambda: self._delete_rule(trigger_id))
        except Exception as error:
            raise UpstreamError(
                "The trigger could not be fully deleted; call delete again to finish.",
                {"trigger_id": trigger_id},
            ) from error
        self._store.delete(
            TriggerLayout.for_trigger(self._settings.artifact_root, trigger_id).record
        )
        LOGGER.info("Deleted trigger %s (runs/ kept)", trigger_id)

    # --- read ------------------------------------------------------------------------------------
    def get(self, owner: str, trigger_id: str) -> TriggerRecord:
        """One trigger of this owner. Another owner's id looks the same as a missing one."""
        found, raw_owner = self._load(trigger_id)
        if found is None and owner and raw_owner == owner:
            raise _UnreadableRecord(
                f"The record of trigger '{trigger_id}' cannot be read; delete the trigger."
            )
        if found is None or found.created_by != owner or found.trigger_id != trigger_id:
            raise NotFoundError(f"No trigger '{trigger_id}'.")
        return found

    def list_triggers(self, owner: str) -> list[TriggerRecord]:
        return self._records(owner)

    def reconcile(self, owner: str | None = None) -> list[dict[str, str]]:
        """Compare the records with AWS and report differences. Changes nothing.

        With an owner, only that owner's triggers are checked. Without one (an operator), rules
        and machines named ``mlf-*`` that have no record are reported too. The result names ARNs,
        so it is for operators, not for a model: a route or tool must never pass ``owner=None``
        for a normal user.
        """
        unreadable: list[str] = []
        records = self._records(owner, unreadable)
        findings: list[dict[str, str]] = [
            {
                "trigger_id": trigger_id,
                "kind": "record_unreadable",
                "detail": "trigger.json no longer validates; delete the trigger",
            }
            for trigger_id in unreadable
        ]
        for record in records:
            try:
                findings.extend(self._drift(record))
            except Exception as error:  # one denied call must not hide every other trigger
                LOGGER.warning("Reconcile of trigger %s failed: %s", record.trigger_id, error)
                findings.append(
                    {
                        "trigger_id": record.trigger_id,
                        "kind": "check_failed",
                        "detail": f"AWS refused a read ({_code(error) or type(error).__name__})",
                    }
                )
        if owner is None:
            known = {resource_name(record.trigger_id) for record in records}
            known.update(resource_name(trigger_id) for trigger_id in unreadable)
            findings.extend(self._orphans(known))
        return findings

    # --- helpers: validation ---------------------------------------------------------------------
    def _require_enabled(self) -> None:
        settings = self._settings
        if not settings.triggers_enabled:
            raise FeatureDisabledError("Triggers are switched off in this deployment.")
        missing = [
            name
            for name, value in (
                ("trigger_events_role_arn", settings.trigger_events_role_arn),
                ("trigger_machine_role_arn", settings.trigger_machine_role_arn),
                ("trigger_dlq_arn", settings.trigger_dlq_arn),
            )
            if not value
        ]
        if missing:
            raise FeatureDisabledError(f"Triggers are not set up: {', '.join(missing)} is empty.")

    @staticmethod
    def _require_state(
        record: TriggerRecord, allowed: frozenset[TriggerState] | set[TriggerState], verb: str
    ) -> None:
        if record.state not in allowed:
            raise ConflictError(f"A trigger that is {record.state.value} cannot be {verb}.")

    def _require_names_unused(self, trigger_id: str) -> None:
        name = resource_name(trigger_id)
        taken = "rule"
        try:
            try:
                self._events.describe_rule(Name=name)
            except Exception as error:
                if not _gone(error):
                    raise
                taken = "state machine" if self._find_machine_arn(trigger_id) else ""
        except Exception as error:
            raise UpstreamError("AWS could not say whether the trigger name is free.") from error
        if taken:
            raise ConflictError(
                f"A {taken} named '{name}' already exists without a trigger record; "
                "an operator must remove it (see reconcile) or use another id."
            )

    @staticmethod
    def _new_id(name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30].strip("-") or "trigger"
        return f"{slug}-{uuid.uuid4().hex[:6]}"

    def _new_record(
        self,
        owner: str,
        trigger_id: str,
        *,
        name: str,
        pipeline: PipelineVersion,
        suffix: str | None,
        file_format: str | None,
        passthrough_columns: list[str] | None,
        caps: dict[str, int] | None,
        session_id: str | None,
    ) -> TriggerRecord:
        if not name or not name.strip():
            raise ValidationError("A trigger needs a name.")
        if suffix and suffix.lower().endswith(".gz"):
            raise ValidationError("Compressed files cannot be scored; use a plain csv or tsv file.")
        resolved = file_format or (detect_format(f"x{suffix}") if suffix else "unknown")
        if resolved == "unknown":
            raise ValidationError("Give a file suffix like .csv or a file format.")
        if resolved not in _SCORABLE_FORMATS:
            raise ValidationError(
                f"A trigger scores {', '.join(sorted(_SCORABLE_FORMATS))} files only."
            )
        defaults = {
            "files_per_day": self._settings.trigger_default_files_per_day,
            "max_file_mb": self._settings.trigger_default_max_file_mb,
            "max_concurrent": self._settings.trigger_default_max_concurrent,
        }
        now = self._clock()
        try:
            return TriggerRecord(
                trigger_id=trigger_id,
                name=name.strip(),
                pipeline_name=pipeline.name,
                pipeline_version=pipeline.version,
                input_prefix=f"{TRIGGER_NAMESPACE}/{trigger_id}/{TRIGGER_INCOMING_DIR}/",
                output_prefix=f"{TRIGGER_NAMESPACE}/{trigger_id}/results/",
                suffix=suffix,
                file_format=resolved,
                passthrough_columns=list(passthrough_columns or []),
                caps=TriggerCaps(**{**defaults, **(caps or {})}),
                created_by=owner,
                session_id=session_id,
                created_at=now,
                updated_at=now,
            )
        except PydanticValidationError as error:
            reasons = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()
            )
            raise ValidationError(f"The trigger is not valid: {reasons}") from error

    def _load(self, trigger_id: Any) -> tuple[TriggerRecord | None, str | None]:
        """The record of ``trigger_id``, or ``(None, owner)`` when it exists but does not validate
        (``owner`` is its ``created_by`` when that can still be read), or ``(None, None)``."""
        if not isinstance(trigger_id, str) or not re.fullmatch(TRIGGER_ID_PATTERN, trigger_id):
            return None, None
        layout = TriggerLayout.for_trigger(self._settings.artifact_root, trigger_id)
        try:
            raw = self._store.read_bytes(layout.record)
        except (ObjectNotFoundError, FileNotFoundError):
            return None, None
        try:
            return TriggerRecord.model_validate_json(raw), None
        except ValueError as error:  # pydantic's ValidationError is a ValueError
            LOGGER.warning("Trigger record %s cannot be read: %s", trigger_id, error)
        try:
            owner = json.loads(raw).get("created_by")
        except (ValueError, AttributeError):
            owner = None
        return None, owner if isinstance(owner, str) else ""

    def _records(
        self, owner: str | None, unreadable: list[str] | None = None
    ) -> list[TriggerRecord]:
        """The records of one owner (or of everyone). One listing with a delimiter and one read
        per trigger: ``runs/``, ``seen/`` and ``failed/`` are never listed. A record that does not
        validate is skipped (its id goes to ``unreadable``), so it cannot break other triggers."""
        prefix = TriggerLayout.namespace_prefix(self._settings.artifact_root)
        found: list[TriggerRecord] = []
        for folder in self._store.list_prefixes(prefix):
            trigger_id = folder.rstrip("/").rsplit("/", 1)[-1]
            record, raw_owner = self._load(trigger_id)
            if record is None:
                mine = owner is None or raw_owner == owner
                if unreadable is not None and raw_owner is not None and mine:
                    unreadable.append(trigger_id)
            elif record.trigger_id == trigger_id and (owner is None or record.created_by == owner):
                found.append(record)
        return sorted(found, key=lambda r: r.trigger_id)

    def _save(self, record: TriggerRecord, **changes: Any) -> TriggerRecord:
        updated = record.model_copy(update={**changes, "updated_at": self._clock()})
        layout = TriggerLayout.for_trigger(self._settings.artifact_root, record.trigger_id)
        write_model(self._store, layout.record, updated)
        return updated

    def _write_state(
        self, layout: TriggerLayout, record: TriggerRecord, state: TriggerState
    ) -> None:
        try:
            write_model(
                self._store,
                layout.record,
                record.model_copy(update={"state": state, "updated_at": self._clock()}),
            )
        except Exception:  # the record is only a marker here; the original error matters more
            LOGGER.exception("Could not mark trigger %s as %s", record.trigger_id, state.value)

    # --- helpers: AWS ----------------------------------------------------------------------------
    def _definition(self, record: TriggerRecord, pipeline: PipelineVersion) -> str:
        """The machine document. The job image is the pipeline's own, else the one manual scoring
        would use; a trigger with no image is refused here, before anything is created."""
        image = pipeline.training_image_uri
        if not image:
            try:
                image = self._image_resolver(self._settings)
            except Exception as error:
                raise ValidationError(f"No job image for the trigger: {error}") from error
        if not image:
            raise ValidationError("No job image for the trigger: none is recorded or configured.")
        return json.dumps(build_trigger_machine(self._settings, record, pipeline, image_uri=image))

    def _create_machine(self, record: TriggerRecord, definition: str) -> str:
        response = self._sfn.create_state_machine(
            name=resource_name(record.trigger_id),
            definition=definition,
            roleArn=self._settings.trigger_machine_role_arn,
            type="STANDARD",
            tags=[{"key": "ml-factory:trigger", "value": record.trigger_id}],
        )
        return response["stateMachineArn"]

    def _update_machine(self, record: TriggerRecord, pipeline: PipelineVersion) -> None:
        arn = record.machine_arn or self._find_machine_arn(record.trigger_id)
        if not arn:
            raise UpstreamError("The trigger's state machine is missing; run reconcile.")
        definition = self._definition(record, pipeline)
        try:
            self._sfn.update_state_machine(
                stateMachineArn=arn,
                definition=definition,
                roleArn=self._settings.trigger_machine_role_arn,
            )
        except Exception as error:
            raise UpstreamError("The state machine could not be updated.") from error

    def _put_rule(self, record: TriggerRecord) -> str:
        response = self._events.put_rule(
            Name=resource_name(record.trigger_id),
            EventPattern=json.dumps(rule_pattern(self._settings, record.trigger_id, record.suffix)),
            State="DISABLED",  # enabled last, once the target exists
            Description=f"ML Factory trigger {record.trigger_id}",
            Tags=[{"Key": "ml-factory:trigger", "Value": record.trigger_id}],
        )
        return response["RuleArn"]

    def _target(self, machine_arn: str) -> dict[str, Any]:
        """The rule target. ``InputPath`` passes the event's ``detail`` as EventBridge serialises
        it; an input template is never used, because its values are not escaped."""
        return {
            "Id": _TARGET_ID,
            "Arn": machine_arn,
            "RoleArn": self._settings.trigger_events_role_arn,
            "InputPath": TRIGGER_INPUT_PATH,
            "RetryPolicy": {
                "MaximumRetryAttempts": _MAX_RETRIES,
                "MaximumEventAgeInSeconds": _MAX_EVENT_AGE_SECONDS,
            },
            "DeadLetterConfig": {"Arn": self._settings.trigger_dlq_arn},
        }

    def _put_target(self, record: TriggerRecord, machine_arn: str) -> None:
        response = self._events.put_targets(
            Rule=resource_name(record.trigger_id), Targets=[self._target(machine_arn)]
        )
        if response.get("FailedEntryCount"):
            raise UpstreamError("EventBridge refused the rule target.")

    def _remove_target(self, trigger_id: str) -> None:
        response = self._events.remove_targets(Rule=resource_name(trigger_id), Ids=[_TARGET_ID])
        entries = (response or {}).get("FailedEntries") or []
        # A target that is already gone is fine; anything else left behind is not.
        if (response or {}).get("FailedEntryCount") and (
            not entries or any(entry.get("ErrorCode") not in _GONE for entry in entries)
        ):
            raise UpstreamError("EventBridge could not remove the rule target.")

    def _delete_rule(self, trigger_id: str) -> None:
        self._events.delete_rule(Name=resource_name(trigger_id))

    def _delete_machine(self, arn: str) -> None:
        self._sfn.delete_state_machine(stateMachineArn=arn)

    def _delete_machine_of(self, trigger_id: str, created: dict[str, str]) -> None:
        """Undo of ``create_state_machine``. When the call gave no ARN (it failed or timed out),
        the machine is looked up by name, in case the call took effect anyway."""
        arn = created.get("machine") or self._find_machine_arn(trigger_id)
        if arn:
            self._delete_machine(arn)

    def _call_events(self, operation: str, **kwargs: Any) -> None:
        try:
            getattr(self._events, operation)(**kwargs)
        except Exception as error:
            raise UpstreamError(f"EventBridge refused {operation}.") from error

    @staticmethod
    def _tolerate(step: Callable[[], None]) -> None:
        """Run a delete step; a resource that is already gone is fine (delete can be repeated)."""
        try:
            step()
        except Exception as error:
            if not _gone(error):
                raise

    def _undo(self, undo: list[tuple[str, Callable[[], None]]]) -> list[str]:
        """Run the undo steps newest first. Returns the ones that failed (left in AWS)."""
        left: list[str] = []
        for label, step in reversed(undo):
            try:
                self._tolerate(step)
            except Exception:
                LOGGER.exception("Undo step %s failed", label)
                left.append(label)
        return left

    def _find_machine_arn(self, trigger_id: str) -> str | None:
        for machine in self._machines():
            if machine["name"] == resource_name(trigger_id):
                return machine["stateMachineArn"]
        return None

    def _machines(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        token: str | None = None
        while True:
            page = self._sfn.list_state_machines(**({"nextToken": token} if token else {}))
            found.extend(page.get("stateMachines", []))
            token = page.get("nextToken")
            if not token:
                return found

    def _stop_executions(self, arn: str) -> None:
        token: str | None = None
        while True:
            args: dict[str, Any] = {"stateMachineArn": arn, "statusFilter": "RUNNING"}
            if token:
                args["nextToken"] = token
            page = self._sfn.list_executions(**args)
            for execution in page.get("executions", []):
                self._sfn.stop_execution(
                    executionArn=execution["executionArn"], cause="trigger deleted"
                )
            token = page.get("nextToken")
            if not token:
                return

    # --- helpers: reconcile ----------------------------------------------------------------------
    def _drift(self, record: TriggerRecord) -> list[dict[str, str]]:
        name, tid = resource_name(record.trigger_id), record.trigger_id
        out: list[dict[str, str]] = []
        live = record.state in _LIVE

        def add(kind: str, detail: str) -> None:
            out.append({"trigger_id": tid, "kind": kind, "detail": detail})

        if record.state in {TriggerState.CREATING, TriggerState.FAILED, TriggerState.DELETING}:
            add("record_state", f"the record is {record.state.value}; AWS may hold leftovers")
        try:
            rule = self._events.describe_rule(Name=name)
        except Exception as error:
            if not _gone(error):
                raise
            rule = None
        if rule is None:
            if live:
                add("rule_missing", f"rule {name} does not exist")
        else:
            wanted = "ENABLED" if record.state is TriggerState.ACTIVE else "DISABLED"
            if live and rule.get("State") != wanted:
                add("rule_state", f"rule is {rule.get('State')}, the record says {wanted}")
            expected = rule_pattern(self._settings, tid, record.suffix)
            if json.loads(rule.get("EventPattern", "{}")) != expected:
                add("rule_pattern", "the rule's event pattern is not the one the service builds")
            targets = self._events.list_targets_by_rule(Rule=name).get("Targets", [])
            if record.machine_arn and [t.get("Arn") for t in targets] != [record.machine_arn]:
                add("rule_target", "the rule does not point at exactly the recorded machine")
            elif record.machine_arn:
                wanted_target = self._target(record.machine_arn)
                (target,) = targets
                fields = ("RoleArn", "InputPath", "InputTransformer", "DeadLetterConfig")
                if any(target.get(f) != wanted_target.get(f) for f in fields):
                    add(
                        "rule_target_settings",
                        "the target's role, input or dead-letter queue is not the service's",
                    )
        arn = record.machine_arn or self._find_machine_arn(tid)
        if arn is None:
            if live:
                add("machine_missing", f"state machine {name} does not exist")
        else:
            try:
                self._sfn.describe_state_machine(stateMachineArn=arn)
            except Exception as error:
                if not _gone(error):
                    raise
                if live:
                    add("machine_missing", f"state machine {name} does not exist")
        return out

    def _orphans(self, known: set[str]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        token: str | None = None
        while True:
            page = self._events.list_rules(
                NamePrefix=NAME_PREFIX, **({"NextToken": token} if token else {})
            )
            for rule in page.get("Rules", []):
                if rule["Name"] not in known:
                    out.append({"trigger_id": "", "kind": "orphan_rule", "detail": rule["Name"]})
            token = page.get("NextToken")
            if not token:
                break
        for machine in self._machines():
            if machine["name"].startswith(NAME_PREFIX) and machine["name"] not in known:
                out.append({"trigger_id": "", "kind": "orphan_machine", "detail": machine["name"]})
        return out


__all__ = ["APPROVAL_REQUIRED", "NAME_PREFIX", "TriggerService", "resource_name", "rule_pattern"]
