from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginIn(_Base):
    email: EmailStr


class LoginPasswordIn(_Base):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class RegisterIn(_Base):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class UserOut(_Base):
    user_id: str
    email: str
    ecom_customer_id: str | None
    last_login_at: datetime | None


class TokenOut(_Base):
    status: Literal["authenticated"] = "authenticated"
    token: str
    user: UserOut


class NeedsPasswordOut(_Base):
    status: Literal["needs_password"] = "needs_password"


class NeedsRegistrationOut(_Base):
    status: Literal["needs_registration"] = "needs_registration"


LoginOut = TokenOut | NeedsPasswordOut | NeedsRegistrationOut
