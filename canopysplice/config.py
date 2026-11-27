"""Fixed upstream and model configuration."""

import tomllib
from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Model(Config):
    id: Identifier
    upstream: Annotated[str, Field(min_length=1)] | None = None
    vision: bool = False
    default: bool = False


class Backend(Config):
    base_url: str
    api: Literal["chat", "responses"] = "chat"
    api_key_env: Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")] | None = None
    models: Annotated[list[Model], Field(min_length=1)]

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        message = "base_url must be an absolute HTTP(S) URL without userinfo, query, or fragment"
        try:
            url = httpx.URL(value)
        except httpx.InvalidURL as exc:
            raise ValueError(message) from exc
        _, _, authority_and_path = value.partition("://")
        authority, _, _ = authority_and_path.partition("/")
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or "@" in authority
            or url.userinfo
            or "?" in value
            or "#" in value
        ):
            raise ValueError(message)
        return str(url).rstrip("/")

    def api_url(self, path: str) -> str:
        base = self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"
        return f"{base}/{path}"


class Server(Config):
    host: Literal["127.0.0.1", "::1", "localhost"] = "127.0.0.1"
    port: Annotated[int, Field(ge=1, le=65535)] = 18180
    ui_backend: Identifier
    timeout_seconds: Annotated[float, Field(gt=0, le=3600)] = 180


class Settings(Config):
    server: Server
    backends: dict[Identifier, Backend]

    @model_validator(mode="after")
    def validate_routes(self):
        ui = self.backends.get(self.server.ui_backend)
        if ui is None or ui.api != "chat":
            raise ValueError("ui_backend must name a Chat Completions backend")
        url = httpx.URL(ui.base_url)
        if url.host not in ("127.0.0.1", "::1", "localhost") or url.path not in ("/", "/v1"):
            raise ValueError("ui_backend must be a loopback URL with no prefix other than /v1")
        default_count = 0
        for name, backend in self.backends.items():
            seen = set()
            for model in backend.models:
                if model.id in seen:
                    raise ValueError(f"duplicate model ID: {name}/{model.id}")
                seen.add(model.id)
                if model.default and backend is not ui:
                    raise ValueError("only a local UI model can be the default")
                default_count += model.default
                if model.upstream is None and (backend is not ui or len(ui.models) != 1):
                    raise ValueError("upstream can only be omitted for a single local UI model")
        if default_count > 1:
            raise ValueError("only one model can be the default")
        return self

    @classmethod
    def from_file(cls, path: Path):
        with path.open("rb") as handle:
            return cls.model_validate(tomllib.load(handle))
