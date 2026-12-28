"""Steering: a user message sent while the agent works (live-team design B).

A steer is a ``user_message`` transcript entry with ``data["steer"] = True``. It does not bump the
session epoch, so a model call in flight is not thrown away. The next model call reads the
transcript fresh and includes it; ``mark_taken`` then stamps ``data["taken_turn"]``.
"""

from __future__ import annotations

from ml_engine.contracts.agent import Session, SessionStatus, TranscriptEntry

__all__ = [
    "MAX_STEER_CHARS",
    "MAX_UNTAKEN_STEERS",
    "STEERABLE",
    "STEER_PREFIX",
    "frame_steer",
    "has_untaken_after",
    "is_steer",
    "mark_taken",
    "place_late",
    "sort_key",
    "untaken_count",
]

MAX_UNTAKEN_STEERS = 5
MAX_STEER_CHARS = 2_000
STEER_PREFIX = "[Steer from the user while you were working] "
#: Statuses where a message is a steer. ``waiting_for_user`` keeps the normal message path.
STEERABLE = frozenset(
    {
        SessionStatus.RUNNING,
        SessionStatus.WAITING_FOR_APPROVAL,
        SessionStatus.WAITING_FOR_JOB,
    }
)


def is_steer(entry: TranscriptEntry) -> bool:
    return entry.kind == "user_message" and entry.data.get("steer") is True


def frame_steer(text: str) -> str:
    return STEER_PREFIX + text


def untaken_count(session: Session) -> int:
    return sum(1 for e in session.transcript if is_steer(e) and "taken_turn" not in e.data)


def has_untaken_after(session: Session, seq: int) -> bool:
    """True when a steer arrived after the transcript position the model call was built from."""
    return any(is_steer(e) and e.seq > seq for e in session.transcript)


def sort_key(entry: TranscriptEntry) -> tuple[int, int, int]:
    """Transcript order for the model, with a late steer placed after the turn it raced with.

    A steer sent during a model call is saved before that call's reply. Without ``place_after``
    the next request would end with the assistant reply, which Bedrock rejects.
    """
    after = entry.data.get("place_after") if is_steer(entry) else None
    if isinstance(after, int) and not isinstance(after, bool):
        return (after, 1, entry.seq)
    return (entry.seq, 0, entry.seq)


def place_late(session: Session, seen_seq: int) -> None:
    """Call after a turn was applied: steers newer than the call move behind its entries."""
    last = session.next_seq - 1
    for entry in session.transcript:
        if is_steer(entry) and entry.seq > seen_seq and "place_after" not in entry.data:
            entry.data["place_after"] = last


def mark_taken(session: Session, seen_seq: int, turn: int) -> list[int]:
    """Stamp steers the model call could see. Returns their seq numbers."""
    taken: list[int] = []
    for entry in session.transcript:
        if is_steer(entry) and entry.seq <= seen_seq and "taken_turn" not in entry.data:
            entry.data["taken_turn"] = turn
            taken.append(entry.seq)
    return taken
