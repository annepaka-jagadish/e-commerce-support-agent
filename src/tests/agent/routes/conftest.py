from __future__ import annotations

import pytest

from support_agent.agent.bootstrap import build_chat_service, build_runtime
from support_agent.agent.routes.deps import get_chat_service
from support_agent.app.main import app
from support_agent.core.config import get_settings


@pytest.fixture
def serve(fx):
    """Puts a scripted-model ChatService behind the real /chat route."""

    def _serve(llm, executor=None):
        settings = get_settings()
        stack = build_runtime(settings, executor=executor or fx.executor(), llm=llm)
        service = build_chat_service(settings, stack)
        app.dependency_overrides[get_chat_service] = lambda: service
        return service

    yield _serve
    app.dependency_overrides.pop(get_chat_service, None)


@pytest.fixture
def auth_header(client, _db_pool, _clean_users):
    """Registers a user through the real auth route and returns its bearer header."""

    async def _register(email: str = "chat.route@example.com") -> dict[str, str]:
        response = await client.post(
            "/auth/register", json={"email": email, "password": "correct-horse-1"}
        )
        assert response.status_code == 201, response.text
        return {"Authorization": f"Bearer {response.json()['token']}"}

    return _register
