"""LangGraph checkpointer for per-turn run state.

This is scratch space, not conversation history: `messages` is the history. A checkpoint holds the
turn's tool observations (order data), so it is deleted when the turn ends. Deletion is best
effort and never raises; a leftover thread is harmless garbage for a later cleanup job.

The checkpointer needs autocommit, no prepared statements and dict rows, which differ from the
app's agent pool, so it owns a small pool of its own.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from support_agent.core.logging import get_logger

log = get_logger()


class Checkpointer:
    def __init__(self, saver: Any, pool: AsyncConnectionPool[Any] | None = None) -> None:
        self._saver = saver
        self._pool = pool

    @classmethod
    async def open(cls, conninfo: str, *, max_size: int = 3) -> Checkpointer:
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo,
            min_size=1,
            max_size=max_size,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=False,
        )
        try:
            await pool.open(wait=True)
        except BaseException:
            await pool.close()
            raise
        return cls(AsyncPostgresSaver(pool), pool)

    @property
    def saver(self) -> Any:
        return self._saver

    async def setup(self) -> None:
        """Create or upgrade the library's own tables. Idempotent; Alembic never touches them."""
        await self._saver.setup()

    async def delete_turn(self, turn_id: str) -> None:
        try:
            await self._saver.adelete_thread(turn_id)
        except Exception as exc:
            log.warning("checkpoint.delete_failed", turn_id=turn_id, error=type(exc).__name__)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
