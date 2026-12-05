import uuid

import pytest

from support_agent.auth.repositories import EcomCustomer, UserRecord
from support_agent.auth.service import Authenticated, AuthService, NeedsPassword, NeedsRegistration
from support_agent.core.errors import (
    AccountDisabled,
    EmailAlreadyRegistered,
    EmailExistsUseLogin,
    InvalidCredentials,
)


class FakeEcomRepo:
    def __init__(self, emails: dict[str, str] | None = None):
        self._emails = {k.lower(): v for k, v in (emails or {}).items()}

    async def find_by_email(self, email: str) -> EcomCustomer | None:
        cid = self._emails.get(email.lower())
        return EcomCustomer(customer_id=cid, email=email) if cid else None


class FakeUserRepo:
    def __init__(self):
        self.by_email: dict[str, UserRecord] = {}
        self.by_id: dict[str, UserRecord] = {}
        self.last_login_touched: list[str] = []

    async def find_by_email(self, email: str) -> UserRecord | None:
        return self.by_email.get(email.lower())

    async def find_by_id(self, user_id: str) -> UserRecord | None:
        return self.by_id.get(user_id)

    async def upsert_for_ecom(self, email: str, ecom_customer_id: str) -> UserRecord:
        existing = self.by_email.get(email.lower())
        if existing is not None:
            return existing
        user = UserRecord(
            id=uuid.uuid4().hex,
            email=email,
            ecom_customer_id=ecom_customer_id,
            password_hash=None,
            status="active",
            last_login_at=None,
        )
        self.by_email[email.lower()] = user
        self.by_id[user.id] = user
        return user

    async def create_with_password(self, email: str, password_hash: str) -> UserRecord:
        user = UserRecord(
            id=uuid.uuid4().hex,
            email=email,
            ecom_customer_id=None,
            password_hash=password_hash,
            status="active",
            last_login_at=None,
        )
        self.by_email[email.lower()] = user
        self.by_id[user.id] = user
        return user

    async def touch_last_login(self, user_id: str) -> None:
        self.last_login_touched.append(user_id)


def _service(ecom_emails=None):
    ecom = FakeEcomRepo(ecom_emails or {})
    users = FakeUserRepo()
    return AuthService(ecom, users), users


@pytest.mark.asyncio
async def test_login_existing_ecom_customer_is_authenticated():
    service, _users = _service({"priya@x.com": "CUS-AAAAAA"})
    result = await service.login("priya@x.com")
    assert isinstance(result, Authenticated)
    assert result.user.ecom_customer_id == "CUS-AAAAAA"
    assert result.user.password_hash is None
    assert result.token


@pytest.mark.asyncio
async def test_login_unknown_email_needs_registration():
    service, _ = _service()
    assert isinstance(await service.login("nobody@x.com"), NeedsRegistration)


@pytest.mark.asyncio
async def test_login_agent_user_needs_password():
    service, _users = _service()
    await service.register("agent@x.com", "hunter2222")
    assert isinstance(await service.login("agent@x.com"), NeedsPassword)


@pytest.mark.asyncio
async def test_login_password_wrong_raises():
    service, _ = _service()
    await service.register("agent@x.com", "hunter2222")
    with pytest.raises(InvalidCredentials):
        await service.login_with_password("agent@x.com", "wrongwrong")


@pytest.mark.asyncio
async def test_login_password_unknown_user_raises():
    service, _ = _service()
    with pytest.raises(InvalidCredentials):
        await service.login_with_password("nobody@x.com", "hunter2222")


@pytest.mark.asyncio
async def test_register_on_ecom_email_raises():
    service, _ = _service({"priya@x.com": "CUS-AAAAAA"})
    with pytest.raises(EmailExistsUseLogin):
        await service.register("priya@x.com", "hunter2222")


@pytest.mark.asyncio
async def test_register_twice_raises():
    service, _ = _service()
    await service.register("agent@x.com", "hunter2222")
    with pytest.raises(EmailAlreadyRegistered):
        await service.register("agent@x.com", "hunter2222")


@pytest.mark.asyncio
async def test_disabled_user_is_rejected_on_login():
    service, users = _service()
    result = await service.register("agent@x.com", "hunter2222")
    assert isinstance(result, Authenticated)
    record = users.by_email["agent@x.com"]
    users.by_email["agent@x.com"] = UserRecord(
        id=record.id,
        email=record.email,
        ecom_customer_id=record.ecom_customer_id,
        password_hash=record.password_hash,
        status="disabled",
        last_login_at=record.last_login_at,
    )
    with pytest.raises(AccountDisabled):
        await service.login_with_password("agent@x.com", "hunter2222")
