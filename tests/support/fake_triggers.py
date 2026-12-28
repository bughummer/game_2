"""EventBridge and Step Functions doubles for the trigger service tests.

Like ``fake_sagemaker``, every request is checked with botocore's own ``ParamValidator`` against
the installed service model, so a malformed call fails the test the way AWS would reject it. State
is kept in memory. ``fail`` scripts an error per operation name; ``log`` is shared by both fakes so
a test can assert the order of calls across services.
"""

from typing import Any

import botocore.session
from botocore.validate import ParamValidator

from tests.support.fake_sagemaker import ClientError

_SESSION = botocore.session.get_session()
_VALIDATOR = ParamValidator()
ACCOUNT = "123456789012"
REGION = "us-east-1"


def _check(service: str, operation: str, kwargs: dict[str, Any]) -> None:
    model = _SESSION.get_service_model(service)
    name = "".join(part.capitalize() for part in operation.split("_"))
    shape = model.operation_model(name).input_shape
    report = _VALIDATOR.validate(kwargs, shape)
    if report.has_errors():
        raise AssertionError(f"{operation} rejected by the API model:\n{report.generate_report()}")


class _Fake:
    service = ""

    def __init__(self, log: list[tuple[str, str]] | None = None) -> None:
        self.log: list[tuple[str, str]] = log if log is not None else []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        #: operation name -> error raised once the request has validated (stays until cleared).
        self.fail: dict[str, Exception] = {}
        #: operation name -> error raised after the call took effect (a timeout on the way back).
        self.fail_after: dict[str, Exception] = {}
        #: operation name -> response returned in place of the normal one (the call takes effect).
        self.respond: dict[str, dict[str, Any]] = {}
        #: When set, the list operations return this many items per page and a next token.
        self.page_size: int | None = None

    def _leave(self, operation: str, response: dict[str, Any]) -> dict[str, Any]:
        if operation in self.fail_after:
            raise self.fail_after[operation]
        return self.respond.get(operation, response)

    def _page(self, items: list[Any], token: str | None) -> tuple[list[Any], str | None]:
        if self.page_size is None:
            return items, None
        start = int(token or 0)
        end = start + self.page_size
        return items[start:end], (str(end) if end < len(items) else None)

    def _enter(self, operation: str, kwargs: dict[str, Any]) -> None:
        _check(self.service, operation, kwargs)
        self.calls.append((operation, kwargs))
        self.log.append((self.service, operation))
        if operation in self.fail:
            raise self.fail[operation]

    def ops(self, operation: str) -> list[dict[str, Any]]:
        return [kwargs for name, kwargs in self.calls if name == operation]


class FakeEvents(_Fake):
    service = "events"

    def __init__(self, log: list[tuple[str, str]] | None = None) -> None:
        super().__init__(log)
        self.rules: dict[str, dict[str, Any]] = {}
        self.targets: dict[str, list[dict[str, Any]]] = {}

    def _rule(self, name: str) -> dict[str, Any]:
        if name not in self.rules:
            raise ClientError("ResourceNotFoundException", f"Rule {name} does not exist.")
        return self.rules[name]

    def put_rule(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("put_rule", kwargs)
        arn = f"arn:aws:events:{REGION}:{ACCOUNT}:rule/{kwargs['Name']}"
        self.rules[kwargs["Name"]] = {
            "Name": kwargs["Name"],
            "Arn": arn,
            "State": kwargs.get("State", "ENABLED"),
            "EventPattern": kwargs.get("EventPattern", ""),
        }
        return self._leave("put_rule", {"RuleArn": arn})

    def put_targets(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("put_targets", kwargs)
        self._rule(kwargs["Rule"])
        self.targets[kwargs["Rule"]] = list(kwargs["Targets"])
        return self._leave("put_targets", {"FailedEntryCount": 0, "FailedEntries": []})

    def enable_rule(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("enable_rule", kwargs)
        self._rule(kwargs["Name"])["State"] = "ENABLED"
        return self._leave("enable_rule", {})

    def disable_rule(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("disable_rule", kwargs)
        self._rule(kwargs["Name"])["State"] = "DISABLED"
        return {}

    def remove_targets(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("remove_targets", kwargs)
        self._rule(kwargs["Rule"])
        self.targets[kwargs["Rule"]] = []
        return self._leave("remove_targets", {"FailedEntryCount": 0, "FailedEntries": []})

    def delete_rule(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("delete_rule", kwargs)
        self._rule(kwargs["Name"])
        del self.rules[kwargs["Name"]]
        self.targets.pop(kwargs["Name"], None)
        return {}

    def describe_rule(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("describe_rule", kwargs)
        return dict(self._rule(kwargs["Name"]))

    def list_targets_by_rule(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("list_targets_by_rule", kwargs)
        self._rule(kwargs["Rule"])
        return {"Targets": list(self.targets.get(kwargs["Rule"], []))}

    def list_rules(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("list_rules", kwargs)
        prefix = kwargs.get("NamePrefix", "")
        rules = [dict(r) for n, r in self.rules.items() if n.startswith(prefix)]
        page, token = self._page(rules, kwargs.get("NextToken"))
        return {"Rules": page, **({"NextToken": token} if token else {})}


class FakeStepFunctions(_Fake):
    service = "stepfunctions"

    def __init__(self, log: list[tuple[str, str]] | None = None) -> None:
        super().__init__(log)
        self.machines: dict[str, dict[str, Any]] = {}
        #: machine ARN -> execution ARNs that are RUNNING.
        self.running: dict[str, list[str]] = {}
        self.stopped: list[str] = []

    @staticmethod
    def arn(name: str) -> str:
        return f"arn:aws:states:{REGION}:{ACCOUNT}:stateMachine:{name}"

    def _machine(self, arn: str) -> dict[str, Any]:
        if arn not in self.machines:
            raise ClientError("StateMachineDoesNotExist", f"{arn} does not exist.")
        return self.machines[arn]

    def create_state_machine(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("create_state_machine", kwargs)
        arn = self.arn(kwargs["name"])
        if arn in self.machines:
            raise ClientError("StateMachineAlreadyExists", kwargs["name"])
        self.machines[arn] = dict(kwargs, stateMachineArn=arn)
        return self._leave("create_state_machine", {"stateMachineArn": arn, "creationDate": 0})

    def update_state_machine(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("update_state_machine", kwargs)
        self._machine(kwargs["stateMachineArn"]).update(kwargs)
        return {"updateDate": 0}

    def delete_state_machine(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("delete_state_machine", kwargs)
        self._machine(kwargs["stateMachineArn"])
        del self.machines[kwargs["stateMachineArn"]]
        return {}

    def describe_state_machine(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("describe_state_machine", kwargs)
        return dict(self._machine(kwargs["stateMachineArn"]))

    def list_state_machines(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("list_state_machines", kwargs)
        machines = [
            {"stateMachineArn": a, "name": m["name"], "type": "STANDARD", "creationDate": 0}
            for a, m in self.machines.items()
        ]
        page, token = self._page(machines, kwargs.get("nextToken"))
        return {"stateMachines": page, **({"nextToken": token} if token else {})}

    def list_executions(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("list_executions", kwargs)
        arns, token = self._page(
            self.running.get(kwargs["stateMachineArn"], []), kwargs.get("nextToken")
        )
        return {
            **({"nextToken": token} if token else {}),
            "executions": [
                {
                    "executionArn": a,
                    "stateMachineArn": kwargs["stateMachineArn"],
                    "name": a.rsplit(":", 1)[-1],
                    "status": "RUNNING",
                    "startDate": 0,
                }
                for a in arns
            ],
        }

    def stop_execution(self, **kwargs: Any) -> dict[str, Any]:
        self._enter("stop_execution", kwargs)
        self.stopped.append(kwargs["executionArn"])
        return {"stopDate": 0}
