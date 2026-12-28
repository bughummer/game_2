"""Bedrock Converse tool-use adapter.

A new client beside ``BedrockReasoningClient`` (which is untouched). The conversation types are
provider-neutral; this module maps them to and from the Bedrock Converse wire format. boto3 is
never imported here: the client is built lazily through ``backend.aws.build_client``.

Nothing is logged beyond the error class, the model id and the Bedrock error code. Exception
text, requests and credentials are never logged.
"""

import json
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

LOGGER = logging.getLogger("ml_factory.agent.converse")

StopReason = Literal["end_turn", "tool_use", "max_tokens", "other"]

TRANSIENT_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelTimeoutException",
        "ModelNotReadyException",
    }
)
CREDENTIAL_CODES = frozenset(
    {"ExpiredTokenException", "ExpiredToken", "UnrecognizedClientException"}
)
# botocore exception class names for timeouts and connection failures (matched by name so that
# botocore is not imported at module level).
TRANSIENT_CLASS_NAMES = frozenset(
    {
        "ReadTimeoutError",
        "ConnectTimeoutError",
        "ConnectionClosedError",
        "EndpointConnectionError",
        "ConnectionError",
        "SSLError",
        "ProxyConnectionError",
        "TimeoutError",
    }
)


# ----- neutral turn types -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolUseRequest:
    request_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TokenUsage:
    #: Every input token the model read this turn, cached or not (what the context holds).
    input_tokens: int
    output_tokens: int
    #: Of ``input_tokens``: read from Bedrock's prompt cache (billed at about a tenth).
    cache_read_input_tokens: int = 0
    #: Of ``input_tokens``: written to the prompt cache (billed at about 1.25 times).
    cache_write_input_tokens: int = 0


@dataclass(frozen=True, slots=True)
class ConverseTurn:
    text: str
    tool_uses: tuple[ToolUseRequest, ...]
    stop_reason: StopReason
    usage: TokenUsage
    model_id: str


# ----- neutral conversation types -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextBlock:
    text: str


@dataclass(frozen=True, slots=True)
class ToolUseBlock:
    request_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    request_id: str
    content: dict[str, Any]  # already enveloped by the results pipeline


Block = TextBlock | ToolUseBlock | ToolResultBlock


@dataclass(frozen=True, slots=True)
class ConverseMessage:
    role: Literal["user", "assistant"]
    blocks: tuple[Block, ...]


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]


# ----- errors -------------------------------------------------------------------------------


class ConverseError(RuntimeError):
    retriable: bool = False

    def __init__(self, message: str = "", *, code: str = "") -> None:
        super().__init__(message)
        self.code = code


class ConverseTransientError(ConverseError):
    """Throttling, 5xx, timeout or connection failure."""

    retriable = True


class ConverseModelUnsupportedError(ConverseError):
    """The configured model does not support Converse tool use."""

    retriable = False

    def __init__(self, model_id: str, reason: str, *, code: str = "") -> None:
        super().__init__(f"model {model_id} does not support tool use: {reason}", code=code)
        self.model_id = model_id
        self.reason = reason


class ConverseRequestError(ConverseError):
    """Invalid request or access denied."""

    retriable = False


class ConverseCredentialsError(ConverseError):
    """Expired or unrecognized credentials."""

    retriable = True  # the session can be resumed once credentials are refreshed


class ConverseClient(Protocol):
    model_id: str

    def converse(
        self,
        *,
        system: str,
        messages: Sequence[ConverseMessage],
        tools: Sequence[ToolDefinition],
        max_tokens: int,
    ) -> ConverseTurn: ...


# ----- wire mapping -------------------------------------------------------------------------


def _block_to_wire(block: Block) -> dict[str, Any]:
    if isinstance(block, TextBlock):
        return {"text": block.text}
    if isinstance(block, ToolUseBlock):
        return {
            "toolUse": {
                "toolUseId": block.request_id,
                "name": block.name,
                "input": block.arguments,
            }
        }
    return {
        "toolResult": {
            "toolUseId": block.request_id,
            "content": [{"json": block.content}],
        }
    }


def build_request(
    model_id: str,
    system: str,
    messages: Sequence[ConverseMessage],
    tools: Sequence[ToolDefinition],
    max_tokens: int,
    *,
    prompt_cache: bool = False,
) -> dict[str, Any]:
    """The Converse request. ``prompt_cache`` marks the fixed part (tool list, then system
    prompt) as cacheable, so later turns read it from Bedrock's cache instead of paying for it
    again. Bedrock orders a request tools, system, messages, so each cache point covers all
    that comes before it. The model sees exactly the same input either way."""
    request: dict[str, Any] = {
        "modelId": model_id,
        "system": [{"text": system}],
        "messages": [
            {"role": m.role, "content": [_block_to_wire(b) for b in m.blocks]} for m in messages
        ],
        "inferenceConfig": {"temperature": 0, "maxTokens": max_tokens},
    }
    if tools:
        request["toolConfig"] = {
            "tools": [
                {
                    "toolSpec": {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": {"json": t.input_schema},
                    }
                }
                for t in tools
            ]
        }
    if prompt_cache:
        if tools:
            request["toolConfig"]["tools"].append(dict(CACHE_POINT))
        request["system"].append(dict(CACHE_POINT))
    return request


#: A Converse cache point block. Everything before it in the request is cached by Bedrock.
CACHE_POINT: dict[str, Any] = {"cachePoint": {"type": "default"}}


def _strip_cache_points(request: dict[str, Any]) -> None:
    """Remove every cache point, for a model that refuses them."""
    request["system"] = [b for b in request["system"] if "cachePoint" not in b]
    tool_config = request.get("toolConfig")
    if tool_config:
        tool_config["tools"] = [t for t in tool_config["tools"] if "cachePoint" not in t]


def parse_response(response: dict[str, Any], model_id: str) -> ConverseTurn:
    message = (response.get("output") or {}).get("message") or {}
    texts: list[str] = []
    uses: list[ToolUseRequest] = []
    for block in message.get("content") or []:
        if "text" in block:
            texts.append(str(block["text"]))
        elif "toolUse" in block:
            use = block["toolUse"]
            arguments = use.get("input")
            uses.append(
                ToolUseRequest(
                    request_id=str(use.get("toolUseId", "")),
                    name=str(use.get("name", "")),
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
            )
    raw_stop = response.get("stopReason")
    stop: StopReason = raw_stop if raw_stop in ("end_turn", "tool_use", "max_tokens") else "other"
    return ConverseTurn(
        text="".join(texts),
        tool_uses=tuple(uses),
        stop_reason=stop,
        usage=_usage(response.get("usage") or {}),
        model_id=model_id,
    )


def _usage(usage: dict[str, Any]) -> TokenUsage:
    return TokenUsage(
        # Bedrock reports cached tokens apart from ``inputTokens``; the total is what the
        # context holds, which the compaction estimate and the counters rely on.
        input_tokens=int(usage.get("inputTokens", 0))
        + int(usage.get("cacheReadInputTokens", 0) or 0)
        + int(usage.get("cacheWriteInputTokens", 0) or 0),
        output_tokens=int(usage.get("outputTokens", 0)),
        cache_read_input_tokens=int(usage.get("cacheReadInputTokens", 0) or 0),
        cache_write_input_tokens=int(usage.get("cacheWriteInputTokens", 0) or 0),
    )


def parse_stream(
    events: Iterable[dict[str, Any]],
    model_id: str,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> ConverseTurn:
    """Fold ConverseStream events into the same ``ConverseTurn`` ``parse_response`` returns.

    Tool input arrives as partial JSON strings and is parsed when its block stops; text that does
    not parse gives ``{}``, as in ``parse_response``. On ``max_tokens`` a tool use that never
    finished or does not parse is dropped (the loop discards a cut-off reply anyway). ``on_event``
    gets ``text_delta``, ``text_end`` and ``tool_start`` dicts; it must not block.
    """
    blocks: dict[int, dict[str, Any]] = {}
    stop_raw: Any = None
    usage: dict[str, Any] = {}
    saw_metadata = False

    def block(index: int, kind: str) -> dict[str, Any]:
        return blocks.setdefault(index, {"kind": kind, "parts": [], "done": False})

    for event in events:
        if "contentBlockStart" in event:
            start = event["contentBlockStart"]
            tool = (start.get("start") or {}).get("toolUse")
            if tool:
                entry = block(int(start.get("contentBlockIndex", 0)), "tool")
                entry["id"] = str(tool.get("toolUseId", ""))
                entry["name"] = str(tool.get("name", ""))
                if on_event is not None:
                    on_event({"type": "tool_start", "tool": entry["name"], "call_id": entry["id"]})
        elif "contentBlockDelta" in event:
            data = event["contentBlockDelta"]
            index = int(data.get("contentBlockIndex", 0))
            delta = data.get("delta") or {}
            if "text" in delta:
                block(index, "text")["parts"].append(str(delta["text"]))
                if on_event is not None:
                    on_event({"type": "text_delta", "text": str(delta["text"])})
            elif "toolUse" in delta:
                block(index, "tool")["parts"].append(str((delta["toolUse"] or {}).get("input", "")))
        elif "contentBlockStop" in event:
            index = int(event["contentBlockStop"].get("contentBlockIndex", 0))
            if index in blocks:
                blocks[index]["done"] = True
                if blocks[index]["kind"] == "text" and on_event is not None:
                    on_event({"type": "text_end"})
        elif "messageStop" in event:
            stop_raw = event["messageStop"].get("stopReason")
        elif "metadata" in event:
            saw_metadata = True
            usage = event["metadata"].get("usage") or {}

    stop: StopReason = stop_raw if stop_raw in ("end_turn", "tool_use", "max_tokens") else "other"
    texts: list[str] = []
    uses: list[ToolUseRequest] = []
    for index in sorted(blocks):
        entry = blocks[index]
        joined = "".join(entry["parts"])
        if entry["kind"] == "text":
            texts.append(joined)
            continue
        arguments: Any = {}
        valid = entry["done"]
        if joined:
            try:
                arguments = json.loads(joined)
            except ValueError:
                valid = False
        if stop == "max_tokens" and not valid:
            continue  # a partial tool use is dropped, as for a cut-off non-streamed reply
        uses.append(
            ToolUseRequest(
                request_id=entry.get("id", ""),
                name=entry.get("name", ""),
                arguments=arguments if isinstance(arguments, dict) else {},
            )
        )
    if not saw_metadata:
        LOGGER.warning("ConverseStream ended without usage metadata model=%s", model_id)
    return ConverseTurn(
        text="".join(texts),
        tool_uses=tuple(uses),
        stop_reason=stop,
        usage=_usage(usage),
        model_id=model_id,
    )


# ----- error classification -----------------------------------------------------------------


def _error_code(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        return str((response.get("Error") or {}).get("Code", ""))
    return ""


def _error_message(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        return str((response.get("Error") or {}).get("Message", ""))
    return ""


def _rejects_temperature(exc: BaseException) -> bool:
    """A ValidationException saying the model does not accept a ``temperature``."""
    return (
        _error_code(exc) == "ValidationException" and "temperature" in _error_message(exc).lower()
    )


def _rejects_cache_point(exc: BaseException) -> bool:
    """A ValidationException saying the model does not accept prompt-cache points."""
    message = _error_message(exc).lower()
    return _error_code(exc) == "ValidationException" and (
        "cachepoint" in message or "cache point" in message or "caching" in message
    )


def _looks_unsupported(message: str) -> bool:
    text = message.lower()
    if "toolconfig" in text:
        return True
    return "tool" in text and (
        "not support" in text or "doesn't support" in text or "unsupported" in text
    )


def classify_error(exc: BaseException, model_id: str) -> ConverseError:
    """Map a boto/botocore exception to a Converse error. Never carries the exception text."""
    code = _error_code(exc)
    if code in CREDENTIAL_CODES:
        return ConverseCredentialsError("credentials expired or not recognized", code=code)
    if code in TRANSIENT_CODES:
        return ConverseTransientError("transient Bedrock error", code=code)
    if code == "ValidationException" and _looks_unsupported(_error_message(exc)):
        return ConverseModelUnsupportedError(model_id, "tool use is not supported", code=code)
    if code:
        return ConverseRequestError("Bedrock rejected the request", code=code)
    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & TRANSIENT_CLASS_NAMES:
        return ConverseTransientError("transient connection error", code=type(exc).__name__)
    return ConverseRequestError("Bedrock call failed", code=type(exc).__name__)


# ----- client -------------------------------------------------------------------------------


class BedrockConverseClient:
    def __init__(
        self,
        client: Any = None,
        *,
        model_id: str,
        retries: int,
        backoff_seconds: float,
        sleep: Callable[[float], None] = time.sleep,
        client_factory: Callable[[], Any] | None = None,
        prompt_cache: bool = False,
    ) -> None:
        self._client = client
        #: Cleared the first time the model refuses cache points.
        self._prompt_cache = prompt_cache
        self._factory = client_factory
        self.model_id = model_id
        self._retries = max(0, retries)
        self._backoff = backoff_seconds
        self._sleep = sleep
        #: Cleared the first time the model refuses ``temperature`` (some newer models do).
        self._send_temperature = True
        #: Cleared when Bedrock denies ``InvokeModelWithResponseStream`` (IAM): then no streaming.
        self._stream_allowed = True

    #: The loop streams only a client that says it can; a fake with a fixed signature is spared.
    supports_stream = True

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        sleep: Callable[[float], None] = time.sleep,
        model_id: str | None = None,
    ) -> "BedrockConverseClient":
        """Build a client whose boto3 client is created on first use.

        ``model_id`` picks another model than the agent's (a team member's model).
        """

        def factory() -> Any:
            from backend.aws import build_client

            return build_client(
                "bedrock-runtime",
                settings,
                read_timeout=settings.agent_converse_read_timeout_seconds,
            )

        return cls(
            model_id=model_id or settings.effective_agent_model_id,
            retries=settings.agent_converse_retries,
            backoff_seconds=settings.agent_converse_backoff_seconds,
            sleep=sleep,
            client_factory=factory,
            prompt_cache=settings.agent_prompt_cache,
        )

    def _boto(self) -> Any:
        if self._client is None:
            if self._factory is None:
                raise ConverseRequestError("no Bedrock client configured")
            self._client = self._factory()
        return self._client

    def converse(
        self,
        *,
        system: str,
        messages: Sequence[ConverseMessage],
        tools: Sequence[ToolDefinition],
        max_tokens: int,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> ConverseTurn:
        """One model call. With ``on_event`` the reply is streamed (ConverseStream) and folded
        into the same ``ConverseTurn``; a retry after events were sent emits ``discard`` first."""
        request = build_request(
            self.model_id, system, messages, tools, max_tokens, prompt_cache=self._prompt_cache
        )
        if not self._send_temperature:
            request["inferenceConfig"].pop("temperature", None)
        attempt = 0
        sent = False

        def tap(event: dict[str, Any]) -> None:
            nonlocal sent
            sent = True
            if on_event is not None:
                on_event(event)

        while True:
            streaming = on_event is not None and self._stream_allowed
            try:
                if streaming:
                    response = self._boto().converse_stream(**request)
                    return parse_stream(response["stream"], self.model_id, tap)
                response = self._boto().converse(**request)
                return parse_response(response, self.model_id)
            except ConverseError:
                raise
            except Exception as exc:  # classified, then re-raised sanitised
                if streaming and sent and on_event is not None:
                    on_event({"type": "discard"})  # the preview of the failed attempt is void
                    sent = False
                if streaming and _error_code(exc) == "AccessDeniedException":
                    LOGGER.warning("Streaming is not allowed for this role; using Converse")
                    self._stream_allowed = False
                    continue
                if _rejects_temperature(exc) and "temperature" in request["inferenceConfig"]:
                    # Newer models refuse a sampling temperature. Drop it for this client's
                    # lifetime and resend at once; this is not a retry of a failed call.
                    LOGGER.info("Model %s refuses temperature; sending without it", self.model_id)
                    self._send_temperature = False
                    request["inferenceConfig"].pop("temperature", None)
                    continue
                if self._prompt_cache and _rejects_cache_point(exc):
                    # Not every model supports prompt caching. Same rule as temperature: drop
                    # the cache points for this client's lifetime and resend at once.
                    LOGGER.info(
                        "Model %s refuses prompt caching; sending without it", self.model_id
                    )
                    self._prompt_cache = False
                    _strip_cache_points(request)
                    continue
                error = classify_error(exc, self.model_id)
                LOGGER.warning(
                    "Converse call failed: %s model=%s code=%s",
                    type(error).__name__,
                    self.model_id,
                    error.code,
                )
                if not isinstance(error, ConverseTransientError) or attempt >= self._retries:
                    raise error from None
                self._sleep(self._backoff * 2**attempt)
                attempt += 1
