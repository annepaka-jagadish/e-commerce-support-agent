from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from support_agent.core import db
from support_agent.core import logging as log


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger = log.get_logger()
    await db.connect()
    logger.info("db.connected")
    try:
        yield
    finally:
        await db.disconnect()
        logger.info("db.disconnected")
