import gzip
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from canopysplice.app import create_app
from canopysplice.config import Settings


def test_direct_http_backend_uses_configured_url_and_key(tmp_path, monkeypatch):
    config = tmp_path / "gateway.toml"
    config.write_text(
        """
[server]
ui_backend = "local"

[backends.local]
base_url = "http://127.0.0.1:18080"
models = [{id = "bonsai"}]

[backends.direct]
base_url = "http://model.example:8080/proxy/v1"
api_key_env = "CANOPY_TEST_DIRECT_KEY"
models = [{id = "chat", upstream = "upstream-chat"}]
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("CANOPY_TEST_DIRECT_KEY", "fake-test-key")
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"model": "upstream-chat", "choices": []})

    app = create_app(Settings.from_file(config), transport=httpx.MockTransport(handle))
    with TestClient(app, base_url="http://localhost:18180") as client:
        models = client.get("/v1/models").json()["data"]
        assert [model["id"] for model in models] == ["local/bonsai", "direct/chat"]
        assert calls == []
        reply = client.post(
            "/v1/chat/completions",
            json={"model": "direct/chat", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer browser-token"},
        )

    assert reply.status_code == 200
    assert reply.json()["model"] == "direct/chat"
    (outbound,) = calls
    assert str(outbound.url) == "http://model.example:8080/proxy/v1/chat/completions"
    assert outbound.headers["authorization"] == "Bearer fake-test-key"
    assert json.loads(outbound.content)["model"] == "upstream-chat"


def test_catalog_matches_native_chat_routing(gateway):
    client, calls, _ = gateway
    listing = client.get("/v1/models").json()
    assert [item["id"] for item in listing["data"]] == [
        "local/bonsai",
        "remote_chat/chat",
        "remote/text",
        "remote/vision",
    ]
    assert [item["model"] for item in listing["models"]] == [item["id"] for item in listing["data"]]
    assert listing["data"][3]["architecture"]["input_modalities"] == ["text", "image"]
    assert calls == []
    reply = client.post(
        "/v1/chat/completions",
        json={
            "model": "local/bonsai",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert reply.status_code == 200
    assert reply.json()["model"] == "local/bonsai"
    assert str(calls[0].url) == "http://127.0.0.1:18080/v1/chat/completions"
    assert json.loads(calls[0].content)["model"] == "exact.gguf"


def test_ui_static_gzip_and_spa_history_route(gateway):
    client, calls, respond = gateway
    html = b"<html><head></head>Bundled UI</html>"
    for method, path, upstream in [
        ("GET", "/", "/"),
        ("HEAD", "/index.html", "/index.html"),
        ("GET", "/chat/c123", "/"),
    ]:
        respond(
            httpx.Response(
                200,
                content=gzip.compress(html),
                headers={
                    "Content-Encoding": "gzip",
                    "Content-Type": "text/html",
                    "Set-Cookie": "upstream-secret=x",
                },
            )
        )
        reply = client.request(method, path)
        assert reply.status_code == 200
        if method == "GET":
            expected = html if path == "/" else html.replace(b"<head>", b'<head><base href="/">')
            assert reply.content == expected
        assert "content-encoding" not in reply.headers
        assert "set-cookie" not in reply.headers
        assert calls[-1].url.path == upstream
        assert calls[-1].headers["accept-encoding"] == "gzip"


def test_props_synthesizes_router_metadata(gateway):
    client, calls, respond = gateway
    respond(
        httpx.Response(
            200,
            json={
                "model_path": "/private/model.gguf",
                "default_generation_settings": {"n_ctx": 4096},
                "ui_settings": {"mcpServers": "[]"},
            },
        )
    )
    local = client.get("/props", params={"model": "local/bonsai"}).json()
    assert local["role"] == "router"
    assert local["model_path"] == "local/bonsai"
    assert local["default_generation_settings"]["n_ctx"] == 4096
    assert "ui_settings" not in local
    assert calls[0].url.params["model"] == "exact.gguf"
    remote = client.get("/props", params={"model": "remote/text"}).json()
    assert remote["modalities"] == {"vision": False, "video": False, "audio": False}
    assert len(calls) == 1


@pytest.mark.parametrize(
    "path",
    [
        "/tools",
        "/cors-proxy",
        "/models/load",
        "/v1/stream",
        "/_app/%2e%2e",
        "/%2F%2Fapi.provider.example/x",
    ],
)
def test_gateway_does_not_proxy_nonasset_routes(gateway, path):
    client, calls, _ = gateway
    assert client.get(path).status_code == 404
    assert not calls


def test_browser_post_controls_precede_any_backend_contact(gateway):
    client, calls, _ = gateway
    path = "/v1/chat/completions"
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    assert client.post(path, json=payload, headers={"Host": "other.example"}).status_code == 400
    assert client.post(path, json=payload, headers={"Origin": "null"}).status_code == 403
    denied = client.post(path, json=payload, headers={"Origin": "https://other.example"})
    assert denied.status_code == 403
    assert "access-control-allow-origin" not in denied.headers
    assert client.post(path, content=json.dumps(payload)).status_code == 415
    assert client.post(path, json={**payload, "model": "unknown"}).status_code == 404
    assert not calls
    assert client.post(path, json=payload, headers={"Origin": "http://localhost:18180"}).is_success


def test_redirect_is_not_followed(gateway, monkeypatch):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, calls, respond = gateway
    respond(httpx.Response(307, headers={"Location": "https://other.example"}))
    reply = client.post("/v1/chat/completions", json={"model": "remote/text", "messages": []})
    assert reply.status_code == 502
    assert "other.example" not in reply.text
    assert len(calls) == 1
    assert calls[0].url.host == "api.provider.example"


def test_missing_backend_key_does_not_fall_back(gateway, monkeypatch):
    monkeypatch.delenv("CANOPY_TEST_KEY", raising=False)
    client, calls, _ = gateway
    assert (
        client.post(
            "/v1/chat/completions",
            json={"model": "remote/text", "messages": []},
            headers={"Authorization": "Bearer not-a-provider-key"},
        ).status_code
        == 503
    )
    assert not calls
