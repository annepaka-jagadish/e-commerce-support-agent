from __future__ import annotations

from fastapi import FastAPI

from support_agent.app import health, lifespan
from support_agent.app.errors import register_exception_handlers
from support_agent.auth.router import router as auth_router

app = FastAPI(title="E-commerce Support Agent", lifespan=lifespan.lifespan)

register_exception_handlers(app)

app.include_router(health.router)
app.include_router(auth_router, prefix="/auth", tags=["auth"])
