from __future__ import annotations

from fastapi import APIRouter

from support_agent.core import db

router = APIRouter()


@router.get("/health")
async def health() -> dict:
    deps = await db.ping()
    healthy = all(deps.values())
    return {"status": "ok" if healthy else "degraded", "deps": deps}
