from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from support_agent.agent.bootstrap import start_agent
from support_agent.core import db
from support_agent.core import logging as log
from support_agent.core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger = log.get_logger()
    await db.connect()
    logger.info("db.connected")
    try:
        agent = await start_agent(get_settings())
        logger.info("agent.started")
        try:
            app.state.chat_service = agent.chat_service
            yield
        finally:
            await agent.close()
            logger.info("agent.stopped")
    finally:
        await db.disconnect()
        logger.info("db.disconnected")
