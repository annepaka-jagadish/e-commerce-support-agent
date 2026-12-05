import httpx
import pytest

NEW_EMAIL = "integration.user@example.com"
NEW_PASSWORD = "hunter2222"


async def _post(client: httpx.AsyncClient, path: str, body: dict) -> httpx.Response:
    return await client.post(path, json=body)


async def test_health(client: httpx.AsyncClient):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


async def test_existing_ecom_customer_login(client: httpx.AsyncClient, ecom_email: str):
    r = await _post(client, "/auth/login", {"email": ecom_email})
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "authenticated"
    assert body["user"]["ecom_customer_id"] is not None

    r = await client.get("/auth/me", headers={"Authorization": f"Bearer {body['token']}"})
    assert r.status_code == 200
    assert r.json()["ecom_customer_id"] == body["user"]["ecom_customer_id"]


async def test_login_again_is_idempotent(client: httpx.AsyncClient, ecom_email: str):
    for _ in range(2):
        r = await _post(client, "/auth/login", {"email": ecom_email})
        assert r.json()["status"] == "authenticated"


async def test_unknown_email_flow(client: httpx.AsyncClient):
    r = await _post(client, "/auth/login", {"email": NEW_EMAIL})
    assert r.json()["status"] == "needs_registration"

    r = await _post(client, "/auth/register", {"email": NEW_EMAIL, "password": NEW_PASSWORD})
    assert r.status_code == 201
    token = r.json()["token"]
    assert r.json()["user"]["ecom_customer_id"] is None

    r = await _post(client, "/auth/login", {"email": NEW_EMAIL})
    assert r.json()["status"] == "needs_password"

    r = await _post(client, "/auth/login-password", {"email": NEW_EMAIL, "password": NEW_PASSWORD})
    assert r.json()["status"] == "authenticated"

    r = await client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["ecom_customer_id"] is None


async def test_register_ecom_email_conflicts(client: httpx.AsyncClient, ecom_email: str):
    r = await _post(client, "/auth/register", {"email": ecom_email, "password": NEW_PASSWORD})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "EMAIL_EXISTS_USE_LOGIN"


async def test_register_twice_conflicts(client: httpx.AsyncClient):
    await _post(client, "/auth/register", {"email": NEW_EMAIL, "password": NEW_PASSWORD})
    r = await _post(client, "/auth/register", {"email": NEW_EMAIL, "password": NEW_PASSWORD})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "EMAIL_ALREADY_REGISTERED"


async def test_wrong_password(client: httpx.AsyncClient):
    await _post(client, "/auth/register", {"email": NEW_EMAIL, "password": NEW_PASSWORD})
    r = await _post(client, "/auth/login-password", {"email": NEW_EMAIL, "password": "wrongwrong"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "INVALID_CREDENTIALS"


async def test_me_unauthenticated(client: httpx.AsyncClient):
    r = await client.get("/auth/me")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "UNAUTHENTICATED"


async def test_me_tampered_token(client: httpx.AsyncClient):
    r = await client.get("/auth/me", headers={"Authorization": "Bearer not.a.token"})
    assert r.status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"email": "not-an-email"},
        {"email": "a@b.com", "extra": "field"},
    ],
)
async def test_login_rejects_bad_bodies(client: httpx.AsyncClient, body: dict):
    r = await _post(client, "/auth/login", body)
    assert r.status_code == 422  # Pydantic validation, extra=forbid
