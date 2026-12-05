from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from support_agent.core.config import get_settings

_ecom_pool: AsyncConnectionPool | None = None
_agent_pool: AsyncConnectionPool | None = None


async def connect() -> None:
    global _ecom_pool, _agent_pool
    settings = get_settings()
    _ecom_pool = AsyncConnectionPool(
        settings.ecom_db_url,
        min_size=1,
        max_size=5,
        open=False,
        kwargs={"row_factory": dict_row},
        name="ecom",
    )
    _agent_pool = AsyncConnectionPool(
        settings.agent_db_url,
        min_size=1,
        max_size=5,
        open=False,
        kwargs={"row_factory": dict_row},
        name="agent",
    )
    await _ecom_pool.open(wait=True)
    await _agent_pool.open(wait=True)


async def disconnect() -> None:
    global _ecom_pool, _agent_pool
    if _ecom_pool is not None:
        await _ecom_pool.close()
        _ecom_pool = None
    if _agent_pool is not None:
        await _agent_pool.close()
        _agent_pool = None


async def ping() -> dict[str, bool]:
    result: dict[str, bool] = {}
    for name, pool in (("ecom", _ecom_pool), ("agent", _agent_pool)):
        if pool is None:
            result[name] = False
            continue
        try:
            async with pool.connection() as conn:
                await conn.execute("SELECT 1")
            result[name] = True
        except Exception:
            result[name] = False
    return result


@asynccontextmanager
async def ecom_connection() -> AsyncIterator[AsyncConnection]:
    if _ecom_pool is None:
        raise RuntimeError("ecom pool not initialised — call db.connect() first")
    async with _ecom_pool.connection() as conn:
        yield conn


@asynccontextmanager
async def agent_connection() -> AsyncIterator[AsyncConnection]:
    if _agent_pool is None:
        raise RuntimeError("agent pool not initialised — call db.connect() first")
    async with _agent_pool.connection() as conn:
        yield conn
