from __future__ import annotations

from typing import NamedTuple

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from support_agent.auth.repositories import EcomCustomerRepo, UserRepo
from support_agent.auth.service import AuthService
from support_agent.core import security
from support_agent.core.errors import AccountDisabled, Unauthenticated

_bearer = HTTPBearer(auto_error=False)


class AuthenticatedUser(NamedTuple):
    user_id: str
    email: str
    ecom_customer_id: str | None


def get_ecom_repo() -> EcomCustomerRepo:
    return EcomCustomerRepo()


def get_user_repo() -> UserRepo:
    return UserRepo()


def get_auth_service(
    ecom_repo: EcomCustomerRepo = Depends(get_ecom_repo),
    user_repo: UserRepo = Depends(get_user_repo),
) -> AuthService:
    return AuthService(ecom_repo, user_repo)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    user_repo: UserRepo = Depends(get_user_repo),
) -> AuthenticatedUser:
    if credentials is None:
        raise Unauthenticated()
    claims = security.decode_access_token(credentials.credentials)
    # Fresh DB read so a disabled account is rejected before token expiry.
    record = await user_repo.find_by_id(claims.user_id)
    if record is None:
        raise Unauthenticated()
    if record.status != "active":
        raise AccountDisabled()
    return AuthenticatedUser(
        user_id=record.id,
        email=record.email,
        ecom_customer_id=record.ecom_customer_id,
    )
