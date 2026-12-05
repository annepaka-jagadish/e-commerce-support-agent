from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

from support_agent.core.config import get_settings
from support_agent.core.errors import InvalidToken

_ISSUER = "ecommerce-support-agent"
_AUDIENCE = "support-agent-api"
_ACCESS = "access"


@dataclass(frozen=True, slots=True)
class Claims:
    user_id: str
    email: str
    ecom_customer_id: str | None
    jti: str
    issued_at: datetime
    expires_at: datetime


def encode_access_token(*, user_id: str, email: str, ecom_customer_id: str | None) -> str:
    settings = get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "email": email,
        "ecom_customer_id": ecom_customer_id,
        "typ": _ACCESS,
        "iss": _ISSUER,
        "aud": _AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(
        payload,
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str) -> Claims:
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            audience=_AUDIENCE,
            issuer=_ISSUER,
            options={"require": ["exp", "iat", "sub", "iss", "aud", "typ"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidToken() from exc

    if payload.get("typ") != _ACCESS:
        raise InvalidToken()

    return Claims(
        user_id=payload["sub"],
        email=payload["email"],
        ecom_customer_id=payload.get("ecom_customer_id"),
        jti=payload["jti"],
        issued_at=datetime.fromtimestamp(payload["iat"], tz=UTC),
        expires_at=datetime.fromtimestamp(payload["exp"], tz=UTC),
    )
