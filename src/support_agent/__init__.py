import asyncio
import sys

# psycopg async needs a selector loop; Windows defaults to Proactor.
# Set here so every entry point (API, scripts, tests) inherits it.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
