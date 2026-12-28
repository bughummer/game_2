"""Live events for the chat page (live-team design A2, A1).

``LiveBus`` is an in-memory, per-process ring buffer of small JSON events per session. It is a
preview channel only: nothing here is persisted and nothing here is the source of truth. The
durable transcript stays in the session document; a ``commit`` event tells the page that it
advanced, and the page reads it with the normal GET.

``StreamPublisher`` turns the raw stream events of one model call into bus events. Text is
scrubbed before it leaves the process (the same ``scrub_sensitive`` the committed entry gets) and
the last ``HOLD_BACK`` characters stay unsent until more text arrives or the call ends, so a URI
split across two deltas is still caught. Tool arguments are never streamed, only the tool name.
Text events carry ``draft: true``: the model's words before narration grounding. A number the
page shows as final comes from the committed entry only.

A call with no consumer costs one lock and one list append per event.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

from backend.agent.results import ScrubContext, scrub_sensitive

__all__ = ["HOLD_BACK", "LiveBus", "SseFrames", "StreamPublisher", "sse_frames"]

_TERMINAL = frozenset({"completed", "failed", "cancelled"})

HOLD_BACK = 64
RING_EVENTS = 200
RING_SECONDS = 60.0
IDLE_DROP_SECONDS = 300.0
MAX_TEXT_EVENT_CHARS = 1_000
#: Live ids of dropped rings that are remembered, so a late client never sees ids restart.
MAX_REMEMBERED_RINGS = 2_000


class _Ring:
    __slots__ = ("events", "last_id", "touched")

    def __init__(self) -> None:
        self.events: deque[tuple[float, dict[str, Any]]] = deque(maxlen=RING_EVENTS)
        self.last_id = 0
        self.touched = 0.0


class LiveBus:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._cond = threading.Condition()
        self._rings: dict[str, _Ring] = {}
        self._floors: dict[str, int] = {}  # last id of a dropped ring, oldest first
        self._clients = 0

    @property
    def clients(self) -> int:
        """Open SSE connections. A slot is taken when a stream starts and freed when it ends."""
        with self._cond:
            return self._clients

    def _acquire_client(self) -> None:
        with self._cond:
            self._clients += 1

    def try_acquire_client(self, limit: int) -> bool:
        """Take an SSE slot if fewer than ``limit`` are open (check and take are one step)."""
        with self._cond:
            if self._clients >= limit:
                return False
            self._clients += 1
            return True

    def release_client(self) -> None:
        with self._cond:
            self._clients = max(0, self._clients - 1)

    def publish(self, sid: str, event: dict[str, Any]) -> int:
        """Append ``event`` and wake waiters. Returns its live id (monotonic per session)."""
        now = self._clock()
        with self._cond:
            ring = self._rings.get(sid)
            if ring is None:
                ring = self._rings[sid] = _Ring()
                ring.last_id = self._floors.pop(sid, 0)
            ring.last_id += 1
            ring.touched = now
            ring.events.append((now, {**event, "id": ring.last_id, "sid": sid}))
            while ring.events and now - ring.events[0][0] > RING_SECONDS:
                ring.events.popleft()
            self._drop_idle(now)
            self._cond.notify_all()
            return ring.last_id

    def last_id(self, sid: str) -> int:
        with self._cond:
            ring = self._rings.get(sid)
            return ring.last_id if ring else self._floors.get(sid, 0)

    def wait(self, sid: str, after: int, timeout: float) -> list[dict[str, Any]]:
        """Events with ``id > after``. Blocks up to ``timeout`` seconds when there are none."""
        deadline = self._clock() + max(0.0, timeout)
        with self._cond:
            while True:
                ring = self._rings.get(sid)
                if ring is not None:
                    found = [e for _, e in ring.events if e["id"] > after]
                    if found:
                        return found
                remaining = deadline - self._clock()
                if remaining <= 0:
                    return []
                self._cond.wait(remaining)

    def commit(self, session: Any) -> None:
        """Store hook: the durable session advanced.

        A team member's commit goes to its lead's ring, tagged with the member's id, so one
        stream per page carries every lane.
        """
        event = {
            "type": "commit",
            "last_seq": session.next_seq - 1,
            "revision": session.revision,
            "status": session.status.value,
        }
        team = getattr(session, "team", None)
        if team is not None and team.role != "lead":
            self.publish(team.lead_id, {**event, "agent": session.session_id})
        else:
            self.publish(session.session_id, event)

    def _drop_idle(self, now: float) -> None:
        # shortcut: after a restart or the floor cap, ids restart at 0, so a client holding a
        # higher Last-Event-ID waits for ids that never come; persist the floor if that matters.
        stale = [k for k, r in self._rings.items() if now - r.touched > IDLE_DROP_SECONDS]
        for key in stale:
            self._floors[key] = self._rings.pop(key).last_id
        while len(self._floors) > MAX_REMEMBERED_RINGS:
            del self._floors[next(iter(self._floors))]


def _frames(bus: LiveBus, sid: str, after: int, ping_seconds: float) -> Iterator[str]:
    """The frames of one session, until the lead's own terminal ``commit``.

    Each frame is ``id`` plus one JSON ``data`` line; a ``: ping`` comment keeps proxies open.
    A member's terminal commit (it carries ``agent``) does not end the stream.
    """
    last = after
    while True:
        events = bus.wait(sid, last, ping_seconds)
        if not events:
            yield ": ping\n\n"
            continue
        for event in events:
            last = event["id"]
            payload = json.dumps(event, separators=(",", ":"), ensure_ascii=False)
            yield f"id: {last}\ndata: {payload}\n\n"
            lead_commit = event.get("agent") in (None, "lead")
            if lead_commit and event.get("type") == "commit" and event.get("status") in _TERMINAL:
                return


def sse_frames(bus: LiveBus, sid: str, after: int, *, ping_seconds: float = 15.0) -> Iterator[str]:
    """Frames for one session. A plain generator (Starlette runs it in a worker thread, so
    ``bus.wait`` may block). The slot is taken when it first runs; the route uses ``SseFrames``,
    which takes it up front."""
    bus._acquire_client()
    try:
        yield from _frames(bus, sid, after, ping_seconds)
    finally:
        bus.release_client()


class SseFrames:
    """Frames for a stream whose slot the caller already took with ``try_acquire_client``.

    The slot is given back once: when the frames end, on ``close()``, or when the object is
    dropped without ever being read (a client that left before the first frame).
    """

    def __init__(self, bus: LiveBus, sid: str, after: int, *, ping_seconds: float = 15.0) -> None:
        self._bus = bus
        self._frames = _frames(bus, sid, after, ping_seconds)
        self._open = True

    def __iter__(self) -> SseFrames:
        return self

    def __next__(self) -> str:
        try:
            return next(self._frames)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._open:
            self._open = False
            try:
                self._frames.close()
            finally:
                self._bus.release_client()  # exactly once, even if the generator close raises

    def __del__(self) -> None:
        self.close()


class StreamPublisher:
    """Publishes the events of ONE model call. Not thread safe; one stream thread owns it."""

    def __init__(
        self, bus: LiveBus, sid: str, turn: int, scrub: ScrubContext, *, agent: str = "lead"
    ) -> None:
        self._bus, self._sid, self._turn, self._scrub = bus, sid, turn, scrub
        self._agent = agent
        self._raw = ""
        self._sent = 0  # characters of the scrubbed text already published
        self._published_anything = False

    def _emit(self, event: dict[str, Any]) -> None:
        self._bus.publish(self._sid, {"agent": self._agent, "turn": self._turn, **event})

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "text_delta":
            self._raw += str(event.get("text", ""))
            self._flush(final=False)
        elif kind == "text_end":
            self._flush(final=True)
        elif kind == "tool_start":
            self._flush(final=True)
            self._emit(
                {
                    "type": "tool_start",
                    "tool": str(event.get("tool", ""))[:100],
                    "call_id": str(event.get("call_id", ""))[:100],
                }
            )
            self._published_anything = True
        elif kind == "discard":
            self.discard()

    def _flush(self, *, final: bool) -> None:
        clean = scrub_sensitive(self._raw, self._scrub)
        end = len(clean) if final else max(self._sent, len(clean) - HOLD_BACK)
        if end <= self._sent:
            return
        chunk = clean[self._sent : end]
        self._sent = end
        for i in range(0, len(chunk), MAX_TEXT_EVENT_CHARS):
            self._emit(
                {"type": "text_delta", "text": chunk[i : i + MAX_TEXT_EVENT_CHARS], "draft": True}
            )
        self._published_anything = True

    def discard(self) -> None:
        """Void the preview of this call (retry, epoch change, cancel)."""
        if self._published_anything:
            self._emit({"type": "discard"})
        self._raw, self._sent, self._published_anything = "", 0, False

    def finish(self) -> None:
        self._flush(final=True)
