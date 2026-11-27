import argparse
import asyncio
from pathlib import Path

import uvicorn
from dotenv import dotenv_values
from pydantic import ValidationError

from .app import create_app
from .config import Settings


class GatewayServer(uvicorn.Server):
    def __init__(self, config, shutdown_event: asyncio.Event):
        super().__init__(config)
        self.shutdown_event = shutdown_event

    async def shutdown(self, sockets=None):
        # Uvicorn drains active responses before calling lifespan teardown.
        self.shutdown_event.set()
        await super().shutdown(sockets)


def main():
    parser = argparse.ArgumentParser(description="CanopySplice local Bonsai gateway")
    parser.add_argument("--config", type=Path, default=Path("canopysplice.toml"))
    parser.add_argument(
        "--env-file", type=Path, help="token file (default: .env next to the config)"
    )
    args = parser.parse_args()
    try:
        settings = Settings.from_file(args.config)
    except (OSError, ValueError, ValidationError) as exc:
        parser.error(str(exc))
    env_file = args.env_file if args.env_file is not None else args.config.with_name(".env")
    try:
        with env_file.open(encoding="utf-8") as handle:
            values = dotenv_values(stream=handle, interpolate=False)
    except FileNotFoundError:
        if args.env_file is not None:
            parser.error(f"Cannot read UTF-8 token file: {env_file}")
        values = {}
    except (OSError, UnicodeError):
        parser.error(f"Cannot read UTF-8 token file: {env_file}")
    token_names = {backend.api_key_env for backend in settings.backends.values()}
    file_tokens = {
        name: value for name, value in values.items() if name in token_names and value is not None
    }
    shutdown_event = asyncio.Event()
    config = uvicorn.Config(
        create_app(settings, file_tokens=file_tokens, shutdown_event=shutdown_event),
        host=settings.server.host,
        port=settings.server.port,
        proxy_headers=False,
    )
    GatewayServer(config, shutdown_event).run()


if __name__ == "__main__":
    main()
