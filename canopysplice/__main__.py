import argparse
from pathlib import Path

import uvicorn
from pydantic import ValidationError

from .app import create_app
from .config import Settings


def main():
    parser = argparse.ArgumentParser(description="CanopySplice local Bonsai gateway")
    parser.add_argument("--config", type=Path, default=Path("canopysplice.toml"))
    args = parser.parse_args()
    try:
        settings = Settings.from_file(args.config)
    except (OSError, ValueError, ValidationError) as exc:
        parser.error(str(exc))
    uvicorn.run(
        create_app(settings),
        host=settings.server.host,
        port=settings.server.port,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
