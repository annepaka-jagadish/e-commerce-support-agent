from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from support_agent.agent.routes.chat import router as chat_router
from support_agent.agent.routes.conversations import router as conversations_router
from support_agent.app import health, lifespan
from support_agent.app.errors import register_exception_handlers
from support_agent.auth.router import router as auth_router
from support_agent.core.config import get_settings

app = FastAPI(title="E-commerce Support Agent", lifespan=lifespan.lifespan)


_settings = get_settings()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
    allow_credentials=False,
    expose_headers=[],
    max_age=600,
)

register_exception_handlers(app)
app.include_router(health.router)
app.include_router(auth_router, prefix="/auth", tags=["auth"])
app.include_router(chat_router, prefix="/chat", tags=["chat"])
app.include_router(conversations_router, prefix="/conversations", tags=["conversations"])
