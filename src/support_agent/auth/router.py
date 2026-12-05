from __future__ import annotations

from fastapi import APIRouter, Depends

from support_agent.auth.deps import (
    AuthenticatedUser,
    get_auth_service,
    get_current_user,
    get_user_repo,
)
from support_agent.auth.repositories import UserRecord, UserRepo
from support_agent.auth.schemas import (
    LoginIn,
    LoginOut,
    LoginPasswordIn,
    NeedsPasswordOut,
    NeedsRegistrationOut,
    RegisterIn,
    TokenOut,
    UserOut,
)
from support_agent.auth.service import (
    Authenticated,
    AuthService,
    LoginResult,
    NeedsPassword,
)
from support_agent.core.errors import Unauthenticated

router = APIRouter()


def _to_response(result: LoginResult) -> LoginOut:
    if isinstance(result, Authenticated):
        return TokenOut(token=result.token, user=_user_out(result.user))
    if isinstance(result, NeedsPassword):
        return NeedsPasswordOut()
    return NeedsRegistrationOut()


def _user_out(user: UserRecord) -> UserOut:
    return UserOut(
        user_id=user.id,
        email=user.email,
        ecom_customer_id=user.ecom_customer_id,
        last_login_at=user.last_login_at,
    )


@router.post("/login", response_model=LoginOut)
async def login(body: LoginIn, service: AuthService = Depends(get_auth_service)) -> LoginOut:
    return _to_response(await service.login(str(body.email)))


@router.post("/login-password", response_model=LoginOut)
async def login_password(
    body: LoginPasswordIn,
    service: AuthService = Depends(get_auth_service),
) -> LoginOut:
    return _to_response(await service.login_with_password(str(body.email), body.password))


@router.post("/register", response_model=LoginOut, status_code=201)
async def register(
    body: RegisterIn,
    service: AuthService = Depends(get_auth_service),
) -> LoginOut:
    return _to_response(await service.register(str(body.email), body.password))


@router.get("/me", response_model=UserOut)
async def me(
    user: AuthenticatedUser = Depends(get_current_user),
    user_repo: UserRepo = Depends(get_user_repo),
) -> UserOut:
    record = await user_repo.find_by_id(user.user_id)
    if record is None:
        raise Unauthenticated()
    return _user_out(record)
