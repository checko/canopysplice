import pytest
from pydantic import ValidationError

from canopysplice.config import Backend, Model, Settings


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:18080",
        "http://[::1]:18080",
        "http://localhost:18080",
        "http://192.168.1.2:18080",
        "http://100.100.1.2:18080",
        "http://203.0.113.10:18080",
        "http://[2001:db8::1]:18080",
        "http://model.example:18080",
        "https://api.provider.example",
    ],
)
@pytest.mark.parametrize("prefix", ["", "/proxy/v1"])
def test_backend_accepts_configured_http_or_https(base_url, prefix):
    backend = Backend(base_url=f"{base_url}{prefix}/", models=[Model(id="chat")])
    assert backend.base_url == base_url + prefix
    assert backend.api_url("chat/completions") == f"{base_url}{prefix or '/v1'}/chat/completions"


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_backend_supports_configured_credentials(scheme):
    backend = Backend(
        base_url=f"{scheme}://model.example/v1",
        api_key_env="REMOTE_MODEL_KEY",
        models=[Model(id="chat")],
    )
    assert backend.api_key_env == "REMOTE_MODEL_KEY"


@pytest.mark.parametrize("flag", ["allow_http", "allow_tailnet_http"])
def test_backend_rejects_obsolete_transport_flags(flag):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Backend.model_validate(
            {"base_url": "http://127.0.0.1", "models": [{"id": "chat"}], flag: True}
        )


@pytest.mark.parametrize(
    "base_url",
    [
        "/v1",
        "http:///v1",
        "ftp://model.example/v1",
        "http://model.example:bad/v1",
        "http://user:password@model.example/v1",
        "http://@model.example/v1",
        "http://model.example/v1?x=1",
        "http://model.example/v1?",
        "http://model.example/v1#fragment",
        "http://model.example/v1#",
    ],
)
def test_backend_rejects_invalid_base_urls(base_url):
    with pytest.raises(ValidationError, match="absolute HTTP"):
        Backend(base_url=base_url, models=[Model(id="chat")])


def test_remote_backend_cannot_serve_the_ui():
    with pytest.raises(ValidationError, match="ui_backend must be a loopback URL"):
        Settings.model_validate(
            {
                "server": {"ui_backend": "remote"},
                "backends": {
                    "remote": {
                        "base_url": "http://model.example/v1",
                        "models": [{"id": "chat", "upstream": "provider-model"}],
                    },
                },
            }
        )
