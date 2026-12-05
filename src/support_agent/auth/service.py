from __future__ import annotations

from dataclasses import dataclass

from psycopg.errors import UniqueViolation

from support_agent.auth.passwords import hash_password, verify_password
from support_agent.auth.repositories import EcomCustomerRepo, UserRecord, UserRepo
from support_agent.core import security
from support_agent.core.errors import (
    AccountDisabled,
    EmailAlreadyRegistered,
    EmailExistsUseLogin,
    InvalidCredentials,
)


@dataclass(frozen=True, slots=True)
class Authenticated:
    token: str
    user: UserRecord


@dataclass(frozen=True, slots=True)
class NeedsPassword:
    pass


@dataclass(frozen=True, slots=True)
class NeedsRegistration:
    pass


LoginResult = Authenticated | NeedsPassword | NeedsRegistration


class AuthService:
    def __init__(self, ecom_repo: EcomCustomerRepo, user_repo: UserRepo) -> None:
        self._ecom = ecom_repo
        self._users = user_repo

    async def login(self, email: str) -> LoginResult:
        customer = await self._ecom.find_by_email(email)
        if customer is not None:
            user = await self._users.upsert_for_ecom(email, customer.customer_id)
            return await self._issue(user)
        existing = await self._users.find_by_email(email)
        if existing is not None and existing.password_hash is not None:
            return NeedsPassword()
        return NeedsRegistration()

    async def login_with_password(self, email: str, password: str) -> LoginResult:
        user = await self._users.find_by_email(email)
        if user is None or user.password_hash is None:
            raise InvalidCredentials()
        if not verify_password(password, user.password_hash):
            raise InvalidCredentials()
        return await self._issue(user)

    async def register(self, email: str, password: str) -> LoginResult:
        # Re-check the store first: the email may have been registered there since the client asked.
        if await self._ecom.find_by_email(email) is not None:
            raise EmailExistsUseLogin()
        if await self._users.find_by_email(email) is not None:
            raise EmailAlreadyRegistered()
        try:
            user = await self._users.create_with_password(email, hash_password(password))
        except UniqueViolation as exc:
            raise EmailAlreadyRegistered() from exc
        return await self._issue(user)

    async def _issue(self, user: UserRecord) -> Authenticated:
        if user.status != "active":
            raise AccountDisabled()
        await self._users.touch_last_login(user.id)
        token = security.encode_access_token(
            user_id=user.id,
            email=user.email,
            ecom_customer_id=user.ecom_customer_id,
        )
        return Authenticated(token=token, user=user)
