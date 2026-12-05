"""Dev server launcher. Pins the SelectorEventLoop psycopg async needs on Windows."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "support_agent.app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        loop="asyncio:SelectorEventLoop",
    )
