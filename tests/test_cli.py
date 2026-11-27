import os
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from canopysplice import __main__ as cli
from canopysplice.app import create_app

KEY = "CANOPY_CLI_TEST_TOKEN"


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    config = tmp_path / "config" / "gateway.toml"
    config.parent.mkdir()
    config.write_text(
        f'''
[server]
ui_backend = "local"

[backends.local]
base_url = "http://127.0.0.1:18080"
models = [{{id = "bonsai"}}]

[backends.remote]
base_url = "https://model.example/v1"
api_key_env = "{KEY}"
models = [{{id = "chat", upstream = "fake-model"}}]
''',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(KEY, raising=False)

    def run(*args):
        headers = []

        def upstream(request):
            headers.append(request.headers["authorization"])
            return httpx.Response(200, json={"choices": []})

        def make_app(settings, **kwargs):
            return create_app(settings, transport=httpx.MockTransport(upstream), **kwargs)

        def serve(server):
            nonlocal response
            with TestClient(server.config.app, base_url="http://localhost") as client:
                response = client.post(
                    "/v1/chat/completions", json={"model": "remote/chat", "messages": []}
                )

        response = None
        monkeypatch.setattr(cli, "create_app", make_app)
        monkeypatch.setattr(cli.GatewayServer, "run", serve)
        monkeypatch.setattr(sys, "argv", ["canopysplice", "--config", str(config), *args])
        cli.main()
        return response, headers

    return config, run


def test_cli_loads_config_sibling_dotenv_without_exporting_token(invoke, monkeypatch):
    config, run = invoke
    monkeypatch.setenv("CANOPY_CLI_TEST_EXPANSION", "must-not-expand")
    config.with_name(".env").write_text(
        f'{KEY}="fake-${{CANOPY_CLI_TEST_EXPANSION}}" # a comment\n', encoding="utf-8"
    )
    (config.parent.parent / ".env").write_text(f"{KEY}=wrong-location\n", encoding="utf-8")
    response, headers = run()
    assert response.status_code == 200
    assert headers == ["Bearer fake-${CANOPY_CLI_TEST_EXPANSION}"]
    assert KEY not in os.environ


def test_cli_explicit_env_file_replaces_default(invoke):
    config, run = invoke
    config.with_name(".env").write_text(f"{KEY}=fake-default\n", encoding="utf-8")
    override = config.parent.parent / ".env.override"
    override.write_text(f"{KEY}=fake-override\n", encoding="utf-8")
    response, headers = run("--env-file", override.name)
    assert response.status_code == 200
    assert headers == ["Bearer fake-override"]


@pytest.mark.parametrize("kind", ["missing", "directory", "invalid-utf8"])
def test_cli_rejects_unreadable_explicit_env_file(invoke, capsys, kind):
    config, run = invoke
    config.with_name(".env").write_text(f"{KEY}=fake-default\n", encoding="utf-8")
    path = config.with_name(".env.override")
    if kind == "directory":
        path.mkdir()
    elif kind == "invalid-utf8":
        path.write_bytes(b"fake-sensitive-data\xff")
    with pytest.raises(SystemExit) as exc:
        run("--env-file", str(path))
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert f"Cannot read UTF-8 token file: {path}" in stderr
    assert "fake-sensitive-data" not in stderr


def test_cli_allows_missing_default_env_file(invoke):
    _, run = invoke
    response, headers = run()
    assert response.status_code == 503
    assert headers == []


@pytest.mark.parametrize("token", ["fake-process-token", "", "invalid token"])
def test_cli_process_environment_takes_priority(invoke, monkeypatch, token):
    config, run = invoke
    config.with_name(".env").write_text(f"{KEY}=fake-default\n", encoding="utf-8")
    monkeypatch.setenv(KEY, token)
    response, headers = run()
    if token == "fake-process-token":
        assert response.status_code == 200
        assert headers == [f"Bearer {token}"]
    else:
        assert response.status_code == 503
        assert headers == []
    assert os.environ[KEY] == token
