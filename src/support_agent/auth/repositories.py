from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from support_agent.core.db import agent_connection, ecom_connection

_USER_COLS = "id::text, email::text, ecom_customer_id, password_hash, status, last_login_at"


@dataclass(frozen=True, slots=True)
class EcomCustomer:
    customer_id: str
    email: str


@dataclass(frozen=True, slots=True)
class UserRecord:
    id: str
    email: str
    ecom_customer_id: str | None
    password_hash: str | None
    status: str
    last_login_at: datetime | None


class EcomCustomerRepo:
    """Read-only lookups against the existing store DB."""

    async def find_by_email(self, email: str) -> EcomCustomer | None:
        async with ecom_connection() as conn:
            cur = await conn.execute(
                "SELECT customer_id, email::text FROM customers WHERE email = %s LIMIT 1",
                (email,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
        return EcomCustomer(**cast("dict[str, Any]", row))


class UserRepo:
    """Read/write against the agent DB."""

    async def find_by_email(self, email: str) -> UserRecord | None:
        async with agent_connection() as conn:
            cur = await conn.execute(
                f"SELECT {_USER_COLS} FROM users WHERE email = %s LIMIT 1",
                (email,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
        return UserRecord(**cast("dict[str, Any]", row))

    async def find_by_id(self, user_id: str) -> UserRecord | None:
        async with agent_connection() as conn:
            cur = await conn.execute(
                f"SELECT {_USER_COLS} FROM users WHERE id = %s LIMIT 1",
                (user_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
        return UserRecord(**cast("dict[str, Any]", row))

    async def upsert_for_ecom(self, email: str, ecom_customer_id: str) -> UserRecord:
        # Link the store account on first login; never overwrite an existing link.
        async with agent_connection() as conn, conn.transaction():
            cur = await conn.execute(
                f"""
                    INSERT INTO users (email, ecom_customer_id)
                    VALUES (%s, %s)
                    ON CONFLICT (email) DO UPDATE
                    SET ecom_customer_id = COALESCE(
                            users.ecom_customer_id, EXCLUDED.ecom_customer_id
                        )
                    RETURNING {_USER_COLS}
                    """,
                (email, ecom_customer_id),
            )
            row = await cur.fetchone()
            assert row is not None
        return UserRecord(**cast("dict[str, Any]", row))

    async def create_with_password(self, email: str, password_hash: str) -> UserRecord:
        async with agent_connection() as conn, conn.transaction():
            cur = await conn.execute(
                f"""
                    INSERT INTO users (email, password_hash)
                    VALUES (%s, %s)
                    RETURNING {_USER_COLS}
                    """,
                (email, password_hash),
            )
            row = await cur.fetchone()
            assert row is not None
        return UserRecord(**cast("dict[str, Any]", row))

    async def touch_last_login(self, user_id: str) -> None:
        async with agent_connection() as conn, conn.transaction():
            await conn.execute(
                "UPDATE users SET last_login_at = now() WHERE id = %s",
                (user_id,),
            )
