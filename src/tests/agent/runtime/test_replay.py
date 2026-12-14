from __future__ import annotations

from typing import Any

import pytest

from support_agent.agent.contracts.streaming import StreamEvent, TextDelta
from support_agent.agent.runtime.replay import chunk_text, replay_text, replay_text_iter


class _FakeSink:
    def __init__(self) -> None:
        self.events: list[StreamEvent] = []

    async def emit(self, event: StreamEvent) -> None:
        self.events.append(event)


# ---- chunk_text ----------------------------------------------------------


@pytest.mark.parametrize(
    "text,size,expected",
    [
        ("", 10, []),
        ("abc", 10, ["abc"]),
        ("abcdefghij", 10, ["abcdefghij"]),
        ("abcdefghijk", 10, ["abcdefghij", "k"]),
        ("abcd", 1, ["a", "b", "c", "d"]),
    ],
)
def test_chunk_text_sizes(text: str, size: int, expected: list[str]) -> None:
    assert chunk_text(text, size=size) == expected


def test_chunk_text_roundtrip() -> None:
    text = "The order was shipped on 14 November and will arrive by 18 November."
    assert "".join(chunk_text(text, size=7)) == text


@pytest.mark.parametrize("bad_size", [0, -1])
def test_chunk_text_rejects_nonpositive_size(bad_size: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("abc", size=bad_size)


# ---- replay_text ---------------------------------------------------------


async def test_replay_empty_emits_nothing() -> None:
    sink = _FakeSink()
    await replay_text(sink, "", delay_seconds=0.0)
    assert sink.events == []


async def test_replay_concatenates_to_input() -> None:
    sink = _FakeSink()
    text = "Hello, your order is on the way."
    await replay_text(sink, text, chunk_size=4, delay_seconds=0.0)
    assert all(isinstance(e, TextDelta) for e in sink.events)
    assert "".join(e.delta for e in sink.events if isinstance(e, TextDelta)) == text


async def test_replay_event_count_matches_chunk_count() -> None:
    sink = _FakeSink()
    text = "abcdefghij"  # 10 chars
    await replay_text(sink, text, chunk_size=3, delay_seconds=0.0)
    # ceil(10/3) = 4 chunks
    assert len(sink.events) == 4


async def test_replay_emits_in_order() -> None:
    sink = _FakeSink()
    await replay_text(sink, "abcdef", chunk_size=2, delay_seconds=0.0)
    deltas = [e.delta for e in sink.events if isinstance(e, TextDelta)]
    assert deltas == ["ab", "cd", "ef"]


async def test_replay_propagates_sink_errors() -> None:
    class _BoomSink:
        async def emit(self, event: Any) -> None:
            raise RuntimeError("sink closed")

    with pytest.raises(RuntimeError):
        await replay_text(_BoomSink(), "abc", delay_seconds=0.0)


async def test_iter_empty_yields_nothing() -> None:
    events = [e async for e in replay_text_iter("", delay_seconds=0.0)]
    assert events == []


async def test_iter_concatenates_to_input() -> None:
    text = "Your order has been shipped."
    events = [e async for e in replay_text_iter(text, chunk_size=4, delay_seconds=0.0)]
    assert "".join(e.delta for e in events) == text


async def test_iter_emits_in_order() -> None:
    events = [e async for e in replay_text_iter("abcdef", chunk_size=2, delay_seconds=0.0)]
    assert [e.delta for e in events] == ["ab", "cd", "ef"]
