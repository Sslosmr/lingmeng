import asyncio
import sys

import uvicorn
from pydantic import ValidationError

from lingmeng.app import createApp
from lingmeng.config import readConfig


def main() -> None:
    if sys.platform == "win32":
        # Psycopg 的异步连接需要 SelectorEventLoop，Windows 默认的 Proactor 不支持。
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        config = readConfig()
    except ValidationError as error:
        raise SystemExit(str(error)) from None
    uvicorn.run(
        createApp(config),
        host=config.apiHost,
        port=config.apiPort,
        workers=1,
        loop="none",
        proxy_headers=False,
        server_header=False,
        timeout_graceful_shutdown=30,
    )


if __name__ == "__main__":
    main()
