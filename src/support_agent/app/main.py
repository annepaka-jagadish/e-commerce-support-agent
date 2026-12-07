from __future__ import annotations

from fastapi import FastAPI

from support_agent.agent.tools.dev_router import router as tools_dev_router
from support_agent.app import health, lifespan
from support_agent.app.errors import register_exception_handlers
from support_agent.auth.router import router as auth_router
from support_agent.core.config import get_settings

app = FastAPI(title="E-commerce Support Agent", lifespan=lifespan.lifespan)

register_exception_handlers(app)

app.include_router(health.router)
app.include_router(auth_router, prefix="/auth", tags=["auth"])
if get_settings().app_env != "production":
    app.include_router(tools_dev_router, prefix="/tools", tags=["tools-dev"])
