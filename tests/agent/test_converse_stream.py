"""ConverseStream folding, the live bus, the stream publisher and the SSE frames (offline)."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest
from botocore.exceptions import ClientError

from backend.agent.converse import (
    BedrockConverseClient,
    ConverseMessage,
    ConverseTransientError,
    TextBlock,
    parse_response,
    parse_stream,
)
from backend.agent.live import HOLD_BACK, LiveBus, StreamPublisher, sse_frames
from backend.agent.results import REDACTED_URI, ScrubContext

MODEL = "m"
MSG = [ConverseMessage("user", (TextBlock("hi"),))]


def _delta(index: int, **delta: Any) -> dict:
    return {"contentBlockDelta": {"contentBlockIndex": index, "delta": delta}}


def _stop(index: int) -> dict:
    return {"contentBlockStop": {"contentBlockIndex": index}}


USAGE = {"metadata": {"usage": {"inputTokens": 20, "outputTokens": 7, "cacheReadInputTokens": 5}}}


def _tool_stream(pieces: list[str], stop: str = "tool_use", finish: bool = True) -> list[dict]:
    events: list[dict] = [
        {"messageStart": {"role": "assistant"}},
        _delta(0, text="Checking."),
        _stop(0),
        {
            "contentBlockStart": {
                "contentBlockIndex": 1,
                "start": {"toolUse": {"toolUseId": "tu1", "name": "get_rows"}},
            }
        },
        *[_delta(1, toolUse={"input": p}) for p in pieces],
    ]
    if finish:
        events.append(_stop(1))
    return [*events, {"messageStop": {"stopReason": stop}}, USAGE]


def test_stream_folds_into_the_same_turn_as_a_whole_response():
    args = {"dataset_id": "d1", "n": 3}
    text = json.dumps(args)
    stream = parse_stream(_tool_stream([text[:5], text[5:9], text[9:]]), MODEL)
    whole = parse_response(
        {
            "output": {
                "message": {
                    "content": [
                        {"text": "Checking."},
                        {"toolUse": {"toolUseId": "tu1", "name": "get_rows", "input": args}},
                    ]
                }
            },
            "stopReason": "tool_use",
            "usage": USAGE["metadata"]["usage"],
        },
        MODEL,
    )
    assert stream == whole
    assert stream.usage.input_tokens == 25 and stream.usage.cache_read_input_tokens == 5


def test_bad_tool_json_gives_empty_arguments_like_parse_response():
    turn = parse_stream(_tool_stream(['{"a": ']), MODEL)
    assert turn.tool_uses[0].arguments == {}


def test_max_tokens_drops_a_partial_tool_use_but_keeps_text():
    turn = parse_stream(_tool_stream(['{"a": '], stop="max_tokens", finish=False), MODEL)
    assert turn.stop_reason == "max_tokens" and turn.tool_uses == () and turn.text == "Checking."


def test_missing_metadata_gives_zero_usage():
    turn = parse_stream([_delta(0, text="x"), {"messageStop": {"stopReason": "end_turn"}}], MODEL)
    assert turn.usage.input_tokens == 0 and turn.text == "x"


def test_events_are_reported_in_order():
    seen: list[dict] = []
    parse_stream(_tool_stream(["{}"]), MODEL, seen.append)
    assert [e["type"] for e in seen] == ["text_delta", "text_end", "tool_start"]
    assert seen[2]["tool"] == "get_rows"


class _StreamBoto:
    def __init__(self, *attempts: Any) -> None:
        self.attempts = list(attempts)
        self.stream_calls = 0
        self.plain_calls = 0

    def converse_stream(self, **_kw: Any) -> dict:
        self.stream_calls += 1
        item = self.attempts.pop(0)
        if isinstance(item, BaseException):
            raise item
        return {"stream": item}

    def converse(self, **_kw: Any) -> dict:
        self.plain_calls += 1
        return {"output": {"message": {"content": [{"text": "plain"}]}}, "stopReason": "end_turn"}


def _err(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "x"}}, "ConverseStream")


def _client(boto: Any, retries: int = 1) -> BedrockConverseClient:
    return BedrockConverseClient(
        boto, model_id=MODEL, retries=retries, backoff_seconds=0, sleep=lambda _s: None
    )


def _call(client: BedrockConverseClient, sink: list[dict]):
    return client.converse(system="s", messages=MSG, tools=[], max_tokens=10, on_event=sink.append)


def _broken_stream():
    yield _delta(0, text="part")
    raise _err("ThrottlingException")


def test_retry_after_deltas_emits_discard_first():
    ok = [_delta(0, text="fresh"), _stop(0), {"messageStop": {"stopReason": "end_turn"}}, USAGE]
    boto = _StreamBoto(_broken_stream(), ok)
    sink: list[dict] = []
    turn = _call(_client(boto), sink)
    assert turn.text == "fresh"
    assert [e["type"] for e in sink] == ["text_delta", "discard", "text_delta", "text_end"]


def test_transient_error_without_retries_left_is_raised_sanitised():
    boto = _StreamBoto(_err("ThrottlingException"))
    with pytest.raises(ConverseTransientError):
        _call(_client(boto, retries=0), [])


def test_access_denied_on_stream_falls_back_to_plain_converse_for_good():
    boto = _StreamBoto(_err("AccessDeniedException"))
    client = _client(boto)
    assert _call(client, []).text == "plain"
    assert _call(client, []).text == "plain"
    assert boto.stream_calls == 1 and boto.plain_calls == 2


def test_no_on_event_means_the_plain_path():
    boto = _StreamBoto()
    turn = _client(boto).converse(system="s", messages=MSG, tools=[], max_tokens=10)
    assert turn.text == "plain" and boto.stream_calls == 0


# ----- bus ----------------------------------------------------------------------------------


def test_bus_orders_events_and_filters_by_after():
    bus = LiveBus()
    ids = [bus.publish("s", {"type": "x", "n": i}) for i in range(3)]
    assert ids == [1, 2, 3]
    assert [e["n"] for e in bus.wait("s", 1, 0)] == [1, 2]
    assert bus.wait("s", 3, 0) == [] and bus.wait("other", 0, 0) == []


def test_bus_ring_keeps_the_last_200():
    bus = LiveBus()
    for i in range(250):
        bus.publish("s", {"type": "x", "n": i})
    events = bus.wait("s", 0, 0)
    assert len(events) == 200 and events[0]["id"] == 51 and events[-1]["id"] == 250


def test_bus_ring_drops_events_older_than_60_seconds():
    now = [0.0]
    bus = LiveBus(clock=lambda: now[0])
    bus.publish("s", {"type": "old"})
    now[0] = 61
    bus.publish("s", {"type": "new"})
    assert [e["type"] for e in bus.wait("s", 0, 0)] == ["new"]


def test_wait_wakes_when_another_thread_publishes():
    bus = LiveBus()
    threading.Timer(0.05, lambda: bus.publish("s", {"type": "x"})).start()
    started = time.monotonic()
    assert len(bus.wait("s", 0, 5)) == 1
    assert time.monotonic() - started < 2


def test_concurrent_publish_keeps_ids_unique_and_monotonic():
    bus = LiveBus()
    threads = [
        threading.Thread(target=lambda: [bus.publish("s", {"type": "x"}) for _ in range(50)])
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ids = [e["id"] for e in bus.wait("s", 0, 0)]
    assert ids == sorted(ids) and len(set(ids)) == len(ids) == 200


# ----- publisher ----------------------------------------------------------------------------


def _texts(bus: LiveBus) -> str:
    return "".join(e["text"] for e in bus.wait("s", 0, 0) if e["type"] == "text_delta")


def test_publisher_holds_back_the_tail_until_the_end():
    bus = LiveBus()
    pub = StreamPublisher(bus, "s", 1, ScrubContext())
    pub({"type": "text_delta", "text": "a" * 100})
    assert _texts(bus) == "a" * (100 - HOLD_BACK)
    pub({"type": "text_end"})
    assert _texts(bus) == "a" * 100
    assert all(e.get("draft") is True for e in bus.wait("s", 0, 0))


def test_publisher_never_leaks_a_uri_split_over_deltas():
    bus = LiveBus()
    pub = StreamPublisher(bus, "s", 1, ScrubContext())
    for piece in ["see ", "s3://my-bucket/", "private/train", ".csv for rows"]:
        pub({"type": "text_delta", "text": piece})
    pub({"type": "text_end"})
    out = _texts(bus)
    assert "my-bucket" not in out and REDACTED_URI in out


def test_publisher_sends_tool_name_only_and_discard_voids_the_preview():
    bus = LiveBus()
    pub = StreamPublisher(bus, "s", 2, ScrubContext())
    pub({"type": "text_delta", "text": "thinking " * 20})
    pub({"type": "tool_start", "tool": "get_rows", "call_id": "tu1"})
    pub({"type": "discard"})
    types = [e["type"] for e in bus.wait("s", 0, 0)]
    assert types[-2:] == ["tool_start", "discard"]
    assert all(e["turn"] == 2 and e["agent"] == "lead" for e in bus.wait("s", 0, 0))


# ----- sse ----------------------------------------------------------------------------------


def test_sse_frames_end_on_a_terminal_commit_and_free_the_slot():
    bus = LiveBus()
    bus.publish("s", {"type": "text_delta", "text": "hi", "draft": True})
    bus.publish("s", {"type": "commit", "status": "completed", "last_seq": 4})
    frames = list(sse_frames(bus, "s", 0, ping_seconds=0.05))
    assert frames[0].startswith("id: 1\ndata: ") and frames[1].startswith("id: 2\n")
    assert json.loads(frames[1].split("data: ")[1])["status"] == "completed"
    assert bus.clients == 0


def test_sse_pings_when_idle_and_releases_the_slot_on_close():
    bus = LiveBus()
    gen = sse_frames(bus, "s", 0, ping_seconds=0.01)
    assert next(gen) == ": ping\n\n"
    assert bus.clients == 1
    gen.close()
    assert bus.clients == 0
