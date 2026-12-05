"""Connect to both databases, ping, disconnect. Exit 0 if both are up."""

import asyncio
import sys

from support_agent.core import db


async def main() -> int:
    await db.connect()
    try:
        status = await db.ping()
        print(status)
        return 0 if all(status.values()) else 1
    finally:
        await db.disconnect()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
