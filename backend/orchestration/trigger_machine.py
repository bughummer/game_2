"""The Step Functions state machine of one trigger (design sections 3, 4, 6). Pure: no AWS call.

``build_trigger_machine`` returns the Amazon States Language (Standard) document for a
``TriggerRecord`` and the ``PipelineVersion`` it pins. The machine gets the ``detail`` object of
the S3 "Object Created" event, unchanged (the rule target sends ``InputPath: $.detail``, see
``TRIGGER_INPUT_PATH``). No input template is used: EventBridge does not escape the values it puts
into a template, so a key with ``"`` or ``\\`` could break or reshape the input.

Steps: refuse an event that is not for this trigger (``Guard``: the artifact bucket and a key under
the trigger's ``incoming/`` folder, with the suffix), claim ``seen/<hash>``, check the size with
``headObject`` (too big goes to ``rejected/``), copy the file to ``runs/<hash>/input`` with
``CopySourceIfMatch``, write the scoring request, run the shared scoring job with
``createProcessingJob.sync``, and on any failure write ``failed/<hash>.json`` and put a
``ScoringFailed`` event. A failure after the claim and before the job gives the claim back, so the
same file can be uploaded again. Every path comes from ``TriggerLayout``; this file only turns a
layout URI that holds ``_HASH`` into a ``States.Format`` (or JSONata) expression.

The run hash is ``States.Hash(bucket|key|etag|version_id, MD5)``: 32 hex characters, the longest
that keeps the job name ``mlf-trigger-<hash>`` under the 63 character limit. It is a dedupe key, not
a security boundary.

Everything that only AWS can confirm is listed in ``docs/trigger_fixes_report.md``: the optimized
integration parameter names, the S3 error names and the "Status Code" text in ``Catch``, an object
inside ``Parameters`` arrays, the conditional put, and the one JSONata state (``CopyInput``).
"""

from __future__ import annotations

import json
from typing import Any

from backend.config import Settings
from backend.orchestration.sagemaker import build_scoring_request
from ml_engine.contracts.pipeline import PipelineVersion, TriggerRecord
from ml_engine.io.layout import TriggerLayout
from ml_engine.io.uri import parse_s3_uri

#: What the rule target sends to the machine: the event's ``detail`` object, as EventBridge
#: serialises it. ``Guard`` and ``Prepare`` read the bucket, key, etag and version id from it.
TRIGGER_INPUT_PATH = "$.detail"

#: A stand-in for the run hash while paths and the job request are built. Replaced by a
#: ``States.Format`` expression over ``$.hash``.
_HASH = "@@HASH@@"
#: Slack between the job's own limit and the task timeout, so SageMaker stops the job first.
_TIMEOUT_SLACK_SECONDS = 300
_S3 = "arn:aws:states:::aws-sdk:s3:"
_RETRY_ERRORS = ["SageMaker.ThrottlingException", "SageMaker.ResourceLimitExceededException"]
#: The one error that means "no such object". Every other S3 error goes to ``ClaimError``.
_NOT_FOUND_ERRORS = ["S3.NoSuchKeyException"]
_GENERIC_S3_ERROR = "S3.S3Exception"
#: The job name is the run hash, so "name in use" means another execution runs the same file.
_JOB_EXISTS_ERRORS = ["SageMaker.ResourceInUseException"]
#: URL-encodes each key segment for ``CopySource`` (S3 decodes it and reads ``?versionId=``).
_COPY_SOURCE_KEY = (
    "$join($map($split($states.input.key, '/'), "
    "function($part) { $encodeUrlComponent($part) }), '/')"
)


# --- placeholder to States.Format ---------------------------------------------------------------
def _escape(text: str, *, braces: bool) -> str:
    text = text.replace("\\", "\\\\").replace("'", "\\'")
    return text.replace("{", "\\{").replace("}", "\\}") if braces else text


def _format(text: str) -> str:
    """``States.Format`` expression for a string that holds ``_HASH`` one or more times."""
    pieces = text.split(_HASH)
    template = "{}".join(_escape(piece, braces=True) for piece in pieces)
    arguments = ", ".join(["$.hash"] * (len(pieces) - 1))
    return f"States.Format('{template}', {arguments})"


def _jsonata(text: str) -> str:
    """JSONata expression for a string that holds ``_HASH`` (JSON string literals joined by &)."""
    pieces = [json.dumps(piece) for piece in text.split(_HASH)]
    return "{% " + " & $states.input.hash & ".join(pieces) + " %}"


def _match_literal(text: str) -> str:
    """``text`` as a literal inside a ``StringMatches`` pattern (``*`` is its only wildcard)."""
    return text.replace("\\", "\\\\").replace("*", "\\*")


def _array_item(text: str) -> str:
    return _format(text) if _HASH in text else f"'{_escape(text, braces=False)}'"


def _convert(value: Any) -> Any:
    """Turn every string that holds ``_HASH`` into a ``.$`` field with an intrinsic function."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(item, str) and _HASH in item:
                out[f"{key}.$"] = _format(item)
            elif (
                isinstance(item, list)
                and item
                and all(isinstance(x, str) for x in item)
                and any(_HASH in x for x in item)
            ):
                out[f"{key}.$"] = "States.Array(" + ", ".join(_array_item(x) for x in item) + ")"
            else:
                out[key] = _convert(item)
        return out
    if isinstance(value, list):
        return [_convert(item) for item in value]
    return value


# --- generator ----------------------------------------------------------------------------------
class _Machine:
    def __init__(
        self,
        settings: Settings,
        record: TriggerRecord,
        pipeline: PipelineVersion,
        *,
        conditional: bool,
        image_uri: str | None,
    ) -> None:
        self.settings = settings
        self.record = record
        self.pipeline = pipeline
        self.conditional = conditional
        self.image_uri = pipeline.training_image_uri or image_uri or settings.stage_image_uri
        if not self.image_uri:
            raise ValueError("A trigger machine needs a job image; none is recorded or configured.")
        self.layout = TriggerLayout.for_trigger(settings.artifact_root, record.trigger_id)
        self.bucket = parse_s3_uri(settings.artifact_root)[0]
        # The machine's own writes carry the same encryption settings as the control plane's.
        self.sse: dict[str, str] = {"ServerSideEncryption": settings.s3_sse}
        if settings.s3_kms_key_id:
            self.sse["SSEKMSKeyId"] = settings.s3_kms_key_id
        self.states: dict[str, dict[str, Any]] = {}

    def s3(self, uri: str, *, write: bool = False, **extra: Any) -> dict[str, Any]:
        bucket, key = parse_s3_uri(uri)
        return {"Bucket": bucket, **_convert({"Key": key}), **(self.sse if write else {}), **extra}

    def task(self, name: str, action: str, parameters: dict[str, Any], **fields: Any) -> None:
        self.states[name] = {
            "Type": "Task",
            "Resource": _S3 + action,
            "Parameters": parameters,
            **fields,
        }

    def to_failure(self, *, release: bool = False) -> list[dict[str, Any]]:
        """Catch everything. ``release`` is for states that run while this execution holds the
        claim and no job exists yet: the failure path then gives the claim back."""
        target = "MarkRelease" if release else "FailDetail"
        return [{"ErrorEquals": ["States.ALL"], "Next": target, "ResultPath": "$.error"}]

    def incoming_pattern(self) -> str:
        """``StringMatches`` pattern of the keys this trigger may read: its ``incoming/`` folder
        under the root key, and the suffix when there is one."""
        prefix = parse_s3_uri(self.layout.incoming_prefix)[1]
        return f"{_match_literal(prefix)}*{_match_literal(self.record.suffix or '')}"

    def build(self) -> dict[str, Any]:
        record, layout = self.record, self.layout
        max_bytes = record.caps.max_file_mb * 1024 * 1024
        runtime = self.settings.processing_max_runtime_seconds

        # 0. Trust nothing in the input: the rule is the first filter, this is the second. An
        #    event for another bucket or a key outside incoming/ ends here, before any S3 call.
        self.states["Guard"] = {
            "Type": "Choice",
            "Choices": [
                {
                    "And": [
                        {"Variable": "$.bucket.name", "IsPresent": True},
                        {"Variable": "$.object.key", "IsPresent": True},
                        {"Variable": "$.object.etag", "IsPresent": True},
                        {"Variable": "$.object.etag", "IsString": True},
                        {"Variable": "$.bucket.name", "StringEquals": self.bucket},
                        {"Variable": "$.object.key", "StringMatches": self.incoming_pattern()},
                    ],
                    "Next": "HasVersion",
                }
            ],
            "Default": "NotForThisTrigger",
        }
        self.states["NotForThisTrigger"] = {
            "Type": "Fail",
            "Error": "EventNotForThisTrigger",
            "Cause": "The event names another bucket or a key outside the trigger's incoming/.",
        }
        # A bucket without versioning sends no version-id.
        self.states["HasVersion"] = {
            "Type": "Choice",
            "Choices": [
                {
                    "And": [
                        {"Variable": "$.object['version-id']", "IsPresent": True},
                        {"Variable": "$.object['version-id']", "IsString": True},
                    ],
                    "Next": "Versioned",
                }
            ],
            "Default": "Unversioned",
        }
        self.states["Versioned"] = {
            "Type": "Pass",
            "Parameters": {"id.$": "$.object['version-id']"},
            "ResultPath": "$.version",
            "Next": "Prepare",
        }
        self.states["Unversioned"] = {
            "Type": "Pass",
            "Result": {"id": ""},
            "ResultPath": "$.version",
            "Next": "Prepare",
        }
        self.states["Prepare"] = {
            "Type": "Pass",
            "Parameters": {
                "bucket.$": "$.bucket.name",
                "key.$": "$.object.key",
                "etag.$": "$.object.etag",
                "hash.$": (
                    "States.Hash(States.Format('{}|{}|{}|{}', $.bucket.name, $.object.key, "
                    "$.object.etag, $.version.id), 'MD5')"
                ),
            },
            "Next": "ClaimDoc",
        }
        self.states["ClaimDoc"] = {
            "Type": "Pass",
            "Parameters": {"hash.$": "$.hash", "key.$": "$.key", "etag.$": "$.etag"},
            "ResultPath": "$.claim",
            "Next": "ClaimPut" if self.conditional else "ClaimHead",
        }
        # 1. Claim seen/<hash>. Head-then-put has a race window of a few milliseconds (at most one
        #    duplicate, which Score then ends as AlreadySeen). The conditional put closes it but is
        #    not verified through this integration. The claim fails closed: only "no such object"
        #    (head) or "precondition failed" (conditional put) is read as an answer; any other S3
        #    error (403, 500, throttling) fails the run instead of scoring or dropping the file.
        claim_put = self.s3(
            layout.seen(_HASH), write=True, **{"Body.$": "States.JsonToString($.claim)"}
        )
        generic = {
            "ErrorEquals": [_GENERIC_S3_ERROR],
            "Next": "ClaimError",
            "ResultPath": "$.error",
        }
        if self.conditional:
            claim_put["IfNoneMatch"] = "*"
            catch = [generic, *self.to_failure()]
            status, answer = "412", "AlreadySeen"
        else:
            catch = self.to_failure()
            status, answer = "404", "ClaimPut"
            self.task(
                "ClaimHead",
                "headObject",
                self.s3(layout.seen(_HASH)),
                ResultPath=None,
                Next="AlreadySeen",
                Catch=[
                    {"ErrorEquals": _NOT_FOUND_ERRORS, "Next": "ClaimPut", "ResultPath": None},
                    generic,
                    *self.to_failure(),
                ],
            )
        self.states["ClaimError"] = {
            "Type": "Choice",
            "Choices": [
                {
                    "Variable": "$.error.Cause",
                    "StringMatches": f"*Status Code: {status}*",
                    "Next": answer,
                }
            ],
            "Default": "FailDetail",
        }
        self.task(
            "ClaimPut", "putObject", claim_put, ResultPath=None, Next="CheckSize", Catch=catch
        )
        self.states["AlreadySeen"] = {"Type": "Succeed", "Comment": "Duplicate event."}

        # 2. Size check on the source object; too big goes to rejected/.
        self.task(
            "CheckSize",
            "headObject",
            {"Bucket": self.bucket, "Key.$": "$.key"},
            ResultPath="$.head",
            Next="SizeOk",
            Catch=self.to_failure(release=True),
        )
        self.states["SizeOk"] = {
            "Type": "Choice",
            "Choices": [
                {
                    "Variable": "$.head.ContentLength",
                    "NumericGreaterThan": max_bytes,
                    "Next": "RejectDetail",
                }
            ],
            "Default": "CopyInput",
        }
        self.states["RejectDetail"] = {
            "Type": "Pass",
            "Parameters": {
                "reason": "file_too_large",
                "max_file_mb": record.caps.max_file_mb,
                "size.$": "$.head.ContentLength",
                "hash.$": "$.hash",
                "key.$": "$.key",
            },
            "ResultPath": "$.reject",
            "Next": "PutRejected",
        }
        self.task(
            "PutRejected",
            "putObject",
            self.s3(
                layout.rejected(_HASH), write=True, **{"Body.$": "States.JsonToString($.reject)"}
            ),
            ResultPath=None,
            Next="ReleaseRejected",
            Catch=self.to_failure(release=True),
        )
        # A rejected file keeps no claim: once the cap is raised the same file can come again.
        self.task(
            "ReleaseRejected",
            "deleteObject",
            self.s3(layout.seen(_HASH)),
            ResultPath=None,
            Next="Rejected",
            Catch=[{"ErrorEquals": ["States.ALL"], "Next": "Rejected", "ResultPath": None}],
        )
        self.states["Rejected"] = {"Type": "Succeed", "Comment": "File over max_file_mb."}

        # 3. Copy the file the event named; an overwrite since the event fails the copy.
        #    The one JSONata state: JSONPath has no URL-encode, and S3 needs an encoded CopySource
        #    (a space, '+', '%', '?' or a non-ASCII character in the key). The bucket is the
        #    artifact bucket, never a value from the input.
        #    shortcut: a JSONata state inside a JSONPath machine is unverified on AWS; if the
        #    account's Step Functions refuses it, go back to Parameters with
        #    "CopySource.$": "States.Format('{}/{}', $.bucket, $.key)" (plain keys only).
        self.states["CopyInput"] = {
            "Type": "Task",
            "QueryLanguage": "JSONata",
            "Resource": _S3 + "copyObject",
            "Arguments": {
                "Bucket": self.bucket,
                "Key": _jsonata(parse_s3_uri(layout.run_input(_HASH))[1]),
                **self.sse,
                "CopySource": "{% "
                + json.dumps(self.bucket + "/")
                + " & "
                + _COPY_SOURCE_KEY
                + " %}",
                "CopySourceIfMatch": "{% $states.input.etag %}",
            },
            "Output": "{% $states.input %}",
            "Next": "BuildRequest",
            "Catch": [
                {
                    "ErrorEquals": ["States.ALL"],
                    "Next": "MarkRelease",
                    "Output": "{% $merge([$states.input, {'error': $states.errorOutput}]) %}",
                }
            ],
        }

        # 4. The ScoringRequest the job reads (from runs/<hash>/scoring/<hash>/request.json).
        pipeline = self.pipeline
        self.states["BuildRequest"] = {
            "Type": "Pass",
            "Parameters": {
                **_convert(
                    {
                        "scoring_id": _HASH,
                        "experiment_id": self.experiment_id,
                        "model_name": pipeline.model_name,
                        "dataset_uri": layout.run_input(_HASH),
                        "file_format": record.file_format,
                        "passthrough_columns": list(record.passthrough_columns),
                        "requested_by": f"trigger:{record.trigger_id}",
                        "model_base": pipeline.snapshot_uri,
                        "pipeline": f"{pipeline.name}@v{pipeline.version}",
                    }
                ),
                "source_uri.$": "States.Format('s3://{}/{}', $.bucket, $.key)",
                "requested_at.$": "$$.State.EnteredTime",
            },
            "ResultPath": "$.request",
            "Next": "PutRequest",
        }
        self.task(
            "PutRequest",
            "putObject",
            self.s3(
                layout.run_request(_HASH),
                write=True,
                **{"Body.$": "States.JsonToString($.request)"},
            ),
            ResultPath=None,
            Next="Score",
            Catch=self.to_failure(release=True),
        )

        # 5. The scoring job (the same request builder as manual scoring). A second execution for
        #    the same file (a duplicate event that passed the claim together with this one) gets
        #    "job name in use" and ends as a duplicate, not as a failure. A job that ran and failed
        #    keeps its claim: the name is used up, so that file needs a new name or new content.
        self.states["Score"] = {
            "Type": "Task",
            "Resource": "arn:aws:states:::sagemaker:createProcessingJob.sync",
            "Parameters": _convert(self.job_request()),
            "ResultPath": None,
            "TimeoutSeconds": runtime + _TIMEOUT_SLACK_SECONDS,
            "Retry": [
                {
                    "ErrorEquals": _RETRY_ERRORS,
                    "IntervalSeconds": 20,
                    "MaxAttempts": 2,
                    "BackoffRate": 2.0,
                }
            ],
            "Catch": [
                {"ErrorEquals": _JOB_EXISTS_ERRORS, "Next": "AlreadySeen", "ResultPath": None},
                *self.to_failure(),
            ],
            "Next": "Done",
        }
        self.states["Done"] = {"Type": "Succeed"}

        # 6. Failure: marker, the claim back when no job ran, event, failed execution.
        self.states["MarkRelease"] = {
            "Type": "Pass",
            "Result": True,
            "ResultPath": "$.release",
            "Next": "FailDetail",
        }
        self.states["FailDetail"] = {
            "Type": "Pass",
            "Parameters": {
                "trigger_id": record.trigger_id,
                "hash.$": "$.hash",
                "key.$": "$.key",
                "error.$": "$.error",
            },
            "ResultPath": "$.fail",
            "Next": "WriteFailed",
        }
        self.task(
            "WriteFailed",
            "putObject",
            self.s3(layout.failed(_HASH), write=True, **{"Body.$": "States.JsonToString($.fail)"}),
            ResultPath=None,
            Next="AfterFailed",
            Catch=[{"ErrorEquals": ["States.ALL"], "Next": "AfterFailed", "ResultPath": None}],
        )
        self.states["AfterFailed"] = {
            "Type": "Choice",
            "Choices": [{"Variable": "$.release", "IsPresent": True, "Next": "ReleaseClaim"}],
            "Default": "EmitFailed",
        }
        self.task(
            "ReleaseClaim",
            "deleteObject",
            self.s3(layout.seen(_HASH)),
            ResultPath=None,
            Next="EmitFailed",
            Catch=[{"ErrorEquals": ["States.ALL"], "Next": "EmitFailed", "ResultPath": None}],
        )
        self.states["EmitFailed"] = {
            "Type": "Task",
            "Resource": "arn:aws:states:::events:putEvents",
            "Parameters": {
                "Entries": [
                    {
                        "Source": "mlf.trigger",
                        "DetailType": "ScoringFailed",
                        "Detail.$": "$.fail",
                    }
                ]
            },
            "ResultPath": None,
            "Next": "ScoringFailed",
            "Catch": [{"ErrorEquals": ["States.ALL"], "Next": "ScoringFailed", "ResultPath": None}],
        }
        self.states["ScoringFailed"] = {
            "Type": "Fail",
            "Error": "ScoringFailed",
            "Cause": "The scoring run failed; see failed/<hash>.json under the trigger.",
        }
        return {
            "Comment": f"ML Factory trigger {record.trigger_id}: score a new file with "
            f"{pipeline.name}@v{pipeline.version}.",
            "StartAt": "Guard",
            "TimeoutSeconds": runtime + 6 * _TIMEOUT_SLACK_SECONDS,
            "States": self.states,
        }

    @property
    def experiment_id(self) -> str:
        return f"trigger-{self.record.trigger_id}"

    def job_request(self) -> dict[str, Any]:
        """The job request: ``build_scoring_request`` plus the trigger tags and the job name."""
        request = build_scoring_request(
            self.settings,
            experiment_id=self.experiment_id,
            execution_id=f"{self.experiment_id}.scoring.{_HASH}",
            artifact_base=self.layout.run_base(_HASH),
            scoring_id=_HASH,
            image_uri=self.image_uri,
        )
        # ``job_name`` would hash a name this long; the hash is only known at run time.
        request["ProcessingJobName"] = f"mlf-trigger-{_HASH}"
        request["Tags"] = [
            *request["Tags"],
            {"Key": "ml-factory:trigger", "Value": self.record.trigger_id},
            {
                "Key": "ml-factory:pipeline",
                "Value": f"{self.pipeline.name}@v{self.pipeline.version}",
            },
        ]
        return request


def build_trigger_machine(
    settings: Settings,
    record: TriggerRecord,
    pipeline: PipelineVersion,
    *,
    conditional_claim: bool = False,
    image_uri: str | None = None,
) -> dict[str, Any]:
    """The Standard state machine for one trigger.

    ``image_uri`` is the job image for a pipeline that recorded none (the caller resolves it the
    way manual scoring does); with no image at all this raises ``ValueError``.
    ``conditional_claim`` claims ``seen/<hash>`` with ``IfNoneMatch: *`` instead of head-then-put.
    shortcut: the conditional put is unverified through the Step Functions S3 integration;
    enable it only after a smoke test in the account.
    """
    return _Machine(
        settings, record, pipeline, conditional=conditional_claim, image_uri=image_uri
    ).build()


__all__ = ["TRIGGER_INPUT_PATH", "build_trigger_machine"]
