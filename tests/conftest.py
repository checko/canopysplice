import httpx
import pytest
from fastapi.testclient import TestClient

from canopysplice.app import create_app
from canopysplice.config import Settings


@pytest.fixture
def gateway():
    settings = Settings.model_validate(
        {
            "server": {"ui_backend": "local"},
            "backends": {
                "local": {
                    "base_url": "http://127.0.0.1:18080",
                    "models": [
                        {"id": "bonsai", "upstream": "exact.gguf", "vision": True},
                    ],
                },
                "remote_chat": {
                    "base_url": "https://chat.provider.example/v1",
                    "models": [
                        {"id": "chat", "upstream": "upstream-chat"},
                    ],
                },
                "remote": {
                    "base_url": "https://api.provider.example/v1",
                    "api": "responses",
                    "api_key_env": "CANOPY_TEST_KEY",
                    "models": [
                        {"id": "text", "upstream": "upstream-text"},
                        {"id": "vision", "upstream": "upstream-vision", "vision": True},
                    ],
                },
            },
        }
    )
    calls = []
    response = httpx.Response(200, json={"model": "exact.gguf", "choices": []})

    def handle(request):
        calls.append(request)
        return response

    def respond(result):
        nonlocal response
        response = result

    with TestClient(
        create_app(settings, transport=httpx.MockTransport(handle)),
        base_url="http://localhost:18180",
    ) as client:
        yield client, calls, respond
