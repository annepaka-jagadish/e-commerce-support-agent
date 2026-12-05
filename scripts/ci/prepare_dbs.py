"""CI-only: create the agent test database and seed a minimal ecom fixture.

Runs against throwaway service containers, never against real data.
"""

import os

import psycopg
from psycopg import sql

AGENT_URL = os.environ["AGENT_DB_URL"]
ECOM_URL = os.environ["ECOM_DB_URL"]

CI_CUSTOMER_ID = "CUS-CITEST1"
CI_CUSTOMER_EMAIL = "ci.customer@example.com"


def _create_database_if_missing(url: str) -> None:
    dbname = url.rsplit("/", 1)[1]
    maintenance = url.rsplit("/", 1)[0] + "/postgres"
    with psycopg.connect(maintenance, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone()
        if exists is None:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))


def _seed_ecom_fixture(url: str) -> None:
    # Only the columns the app reads. This is not the real ecom schema.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS citext")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS customers (
                customer_id TEXT PRIMARY KEY,
                email CITEXT NOT NULL UNIQUE
            )
            """
        )
        conn.execute(
            """
            INSERT INTO customers (customer_id, email)
            VALUES (%s, %s)
            ON CONFLICT (customer_id) DO NOTHING
            """,
            (CI_CUSTOMER_ID, CI_CUSTOMER_EMAIL),
        )


if __name__ == "__main__":
    _create_database_if_missing(AGENT_URL)
    _seed_ecom_fixture(ECOM_URL)
    print("test databases ready")
