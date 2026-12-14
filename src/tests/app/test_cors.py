from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from httpx import ASGITransport, AsyncClient

from support_agent.app.main import app as production_app
from support_agent.core.config import Settings

# ---- production app: wiring checks (timing-independent) ------------------


def test_cors_middleware_installed_on_production_app() -> None:
    classes = [m.cls for m in production_app.user_middleware]
    assert CORSMiddleware in classes


def test_production_app_uses_settings_for_cors_kwargs() -> None:
    """The middleware kwargs come from Settings, whatever CORS_ORIGINS resolves to."""
    from support_agent.core.config import get_settings

    cors_entries = [m for m in production_app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors_entries) == 1
    kwargs = cors_entries[0].kwargs
    assert kwargs["allow_origins"] == get_settings().cors_origin_list
    assert kwargs["allow_methods"] == ["GET", "POST", "DELETE"]
    assert kwargs["allow_headers"] == ["Authorization", "Content-Type"]
    assert kwargs["allow_credentials"] is False


# ---- Settings parsing ----------------------------------------------------


def test_cors_origin_list_empty_by_default() -> None:
    assert Settings(cors_origins="").cors_origin_list == []


def test_cors_origin_list_parses_comma_separated() -> None:
    s = Settings(cors_origins="http://a.example, http://b.example ,")
    assert s.cors_origin_list == ["http://a.example", "http://b.example"]


def test_cors_origin_list_single_origin() -> None:
    assert Settings(cors_origins="http://localhost:5173").cors_origin_list == [
        "http://localhost:5173"
    ]


# ---- CORSMiddleware behavior (fresh app, same config as production) ------


@pytest.fixture
async def cors_client() -> AsyncIterator[AsyncClient]:
    test_app = FastAPI()
    test_app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://test.example"],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        allow_credentials=False,
        expose_headers=[],
        max_age=600,
    )

    @test_app.get("/ping")
    async def _ping() -> dict[str, str]:
        return {"pong": "ok"}

    @test_app.post("/echo")
    async def _echo() -> dict[str, str]:
        return {"ok": "true"}

    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_preflight_from_allowed_origin(cors_client: AsyncClient) -> None:
    r = await cors_client.options(
        "/ping",
        headers={
            "Origin": "http://test.example",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization",
        },
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://test.example"
    assert "authorization" in r.headers["access-control-allow-headers"].lower()
    assert "GET" in r.headers["access-control-allow-methods"]


async def test_preflight_from_disallowed_origin_omits_header(
    cors_client: AsyncClient,
) -> None:
    r = await cors_client.options(
        "/ping",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in r.headers


async def test_preflight_rejects_unlisted_method(cors_client: AsyncClient) -> None:
    """PUT is not in allow_methods; preflight should not permit it."""
    r = await cors_client.options(
        "/ping",
        headers={
            "Origin": "http://test.example",
            "Access-Control-Request-Method": "PUT",
        },
    )
    # Starlette returns 400 when the method is not allowed.
    assert r.status_code == 400


async def test_actual_request_from_allowed_origin_gets_header(
    cors_client: AsyncClient,
) -> None:
    r = await cors_client.get("/ping", headers={"Origin": "http://test.example"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://test.example"


async def test_actual_request_from_disallowed_origin_omits_header(
    cors_client: AsyncClient,
) -> None:
    r = await cors_client.get("/ping", headers={"Origin": "http://evil.example"})
    assert r.status_code == 200
    assert "access-control-allow-origin" not in r.headers


async def test_sse_post_is_covered_by_cors(cors_client: AsyncClient) -> None:
    """POST is in allow_methods, so an SSE-style POST is allowed cross-origin."""
    r = await cors_client.options(
        "/echo",
        headers={
            "Origin": "http://test.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://test.example"
