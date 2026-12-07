"""Read-only DB session for read-risk tools.

`SET TRANSACTION READ ONLY` means that even a buggy read query cannot modify data.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from support_agent.core.db import ecom_connection


@asynccontextmanager
async def read_only_connection() -> AsyncIterator[Any]:
    async with ecom_connection() as conn, conn.transaction():
        await conn.execute("SET TRANSACTION READ ONLY")
        yield conn
