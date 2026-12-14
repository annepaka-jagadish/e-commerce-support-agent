import asyncio
import os
import sys
from pathlib import Path

import httpx
import psycopg
import pytest

# Must precede any support_agent import: get_settings() is lru_cache'd.
os.environ.setdefault(
    "AGENT_DB_URL",
    "postgresql://agent_admin:change_me_agent@localhost:5433/agentdb_test",
)
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("CORS_ORIGINS", "http://test.example")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from support_agent.core import db  # noqa: E402

TEST_DB_URL = os.environ["AGENT_DB_URL"]
MAINTENANCE_URL = TEST_DB_URL.rsplit("/", 1)[0] + "/postgres"
TEST_DB_NAME = TEST_DB_URL.rsplit("/", 1)[1]


@pytest.fixture(scope="session", autouse=True)
def _agent_test_db():
    # Fresh DB every session: no stale alembic_version, no drift from deleted branches.
    try:
        with psycopg.connect(MAINTENANCE_URL, autocommit=True) as c:
            # c.execute(f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}" WITH (FORCE)')
            c.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    except psycopg.errors.DuplicateDatabase:
        pass

    from alembic import command
    from alembic.config import Config

    from support_agent.core.config import get_settings

    get_settings.cache_clear()
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    command.upgrade(cfg, "head")


@pytest.fixture
async def _db_pool(_agent_test_db):
    await db.connect()
    try:
        yield
    finally:
        await db.disconnect()


@pytest.fixture
async def _clean_users(_db_pool):
    async with db.agent_connection() as conn, conn.transaction():
        await conn.execute("TRUNCATE users CASCADE")
    yield


@pytest.fixture
async def ecom_email(_db_pool):
    async with db.ecom_connection() as conn:
        cur = await conn.execute("SELECT email::text FROM customers LIMIT 1")
        row = await cur.fetchone()
    if row is None:
        pytest.skip("ecom DB has no customers — cannot run integration tests")
    return row["email"]


@pytest.fixture
async def client(_clean_users):
    from support_agent.app.main import app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c
