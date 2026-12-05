"""Verify the ecom customer lookup and user upsert against real data."""

import asyncio
import sys

from support_agent.auth.repositories import EcomCustomerRepo, UserRepo
from support_agent.core import db


async def main(email: str) -> int:
    await db.connect()
    try:
        customer = await EcomCustomerRepo().find_by_email(email)
        print("ecom customer:", customer)
        if customer is None:
            print("no customer found — check the email and the customers table columns")
            return 1

        user = await UserRepo().upsert_for_ecom(email, customer.customer_id)
        print("agent user:   ", user)
        again = await UserRepo().find_by_email(email)
        print("round-trip:   ", again)
        return 0
    finally:
        await db.disconnect()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: uv run python scripts/check_auth_repos.py <email>")
        sys.exit(2)
    sys.exit(asyncio.run(main(sys.argv[1])))
