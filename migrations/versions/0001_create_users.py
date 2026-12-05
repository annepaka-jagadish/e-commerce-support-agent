"""create users

Revision ID: 0001
Revises:
Create Date: 2026-12-04
"""

from __future__ import annotations

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS citext")
    op.execute(
        """
        CREATE TABLE users (
            id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            email            CITEXT NOT NULL UNIQUE,
            ecom_customer_id TEXT UNIQUE,
            password_hash    TEXT,
            status           TEXT NOT NULL DEFAULT 'active'
                             CHECK (status IN ('active', 'disabled')),
            created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_login_at    TIMESTAMPTZ
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE users")
