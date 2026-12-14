"""Chunked replay of a buffered reply. Pure helpers + a small async driver."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from support_agent.agent.contracts.streaming import EventSink, TextDelta

DEFAULT_CHUNK_SIZE = 10
DEFAULT_DELAY_SECONDS = 0.015


def chunk_text(text: str, *, size: int = DEFAULT_CHUNK_SIZE) -> list[str]:
    """Split `text` into chunks of at most `size` characters, in order.

    `''.join(chunk_text(t, size=n)) == t` for every `t`. Empty text returns [].
    """
    if size < 1:
        raise ValueError("chunk size must be positive")
    if not text:
        return []
    return [text[i : i + size] for i in range(0, len(text), size)]


async def replay_text(
    sink: EventSink,
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
) -> None:
    """Emit `text` as `TextDelta` events, one per chunk, with a small delay between."""
    chunks = chunk_text(text, size=chunk_size)
    for i, chunk in enumerate(chunks):
        if i > 0 and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        await sink.emit(TextDelta(delta=chunk))


async def replay_text_iter(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
) -> AsyncIterator[TextDelta]:
    """Yield `TextDelta` events one per chunk of `text`, with `delay_seconds` between."""
    for i, chunk in enumerate(chunk_text(text, size=chunk_size)):
        if i > 0 and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        yield TextDelta(delta=chunk)
